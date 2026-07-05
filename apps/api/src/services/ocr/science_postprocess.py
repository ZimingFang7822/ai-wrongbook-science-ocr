import re
from dataclasses import dataclass

from src.services.ocr.base import OCRToken


MATH_FUNCTIONS = ("ln", "sin", "cos", "tan", "log", "lim", "max", "min")
PHYSICS_UNITS = (
    "m/s",
    "m/s^2",
    "cm^2",
    "cm^3",
    "dm^2",
    "dm^3",
    "kg/m^3",
    "N",
    "Pa",
    "W",
    "kW·h",
    "V",
    "A",
    "Hz",
    "Ω",
)
CHEMISTRY_TOKENS = (
    "H2",
    "O2",
    "N2",
    "Cl2",
    "CO",
    "CO2",
    "H2O",
    "CH4",
    "CH3COOH",
    "NaCl",
    "NaOH",
    "HCl",
    "H2SO4",
)
PHYSICS_KEYWORDS = ("电压", "电流", "电阻", "压强", "速度", "加速度", "密度", "功率")
CHEMISTRY_KEYWORDS = ("化学", "方程式", "催化剂", "离子", "分子", "原子", "化合价")
SUPERSCRIPT_TRANSLATION = str.maketrans({
    "²": "^2",
    "³": "^3",
    "⁰": "^0",
    "¹": "^1",
    "⁴": "^4",
    "⁵": "^5",
    "⁶": "^6",
    "⁷": "^7",
    "⁸": "^8",
    "⁹": "^9",
})

TOKEN_PATTERN = re.compile(
    r"(?:[A-Za-z]+(?:_[A-Za-z0-9]+)?)"
    r"|(?:\d+\.\d+|\d+)"
    r"|(?:[+\-*/=(){}\[\]^_])"
    r"|(?:[Ω℃°·/]+)"
    r"|(?:[\u4e00-\u9fff]+)"
)

FORMULA_SIGNS = set("=+-*/×÷()[]{}<>≤≥^_:.√∑∫→←↔")


def classify_content_shape(text: str) -> str:
    """Classify OCR text as 'text', 'formula', or 'hybrid'.

    The classifier inspects character composition (CJK vs Latin vs digit vs
    operator) to decide whether the line is pure text, a pure formula, or a
    mix of both.  This is used by HybridScienceOCRAdapter to select which
    engine's output should serve as the text base.
    """
    stripped = (text or "").strip()
    if not stripped:
        return "text"

    has_sign = any(char in FORMULA_SIGNS for char in stripped)
    has_digit_var = bool(re.search(r"[A-Za-z]\s*\d|\d\s*[A-Za-z]", stripped))
    has_fraction = bool(re.search(r"\d+\s*/\s*\d+", stripped))
    has_science = bool(re.search(r"\b(?:m/s|kg/m|CO2|H2O|NaCl|CH4|SO4)\b", stripped))

    if not (has_sign or has_digit_var or has_fraction or has_science):
        return "text"

    compact = re.sub(r"\s+", "", stripped)
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", compact))
    latin_count = len(re.findall(r"[A-Za-z]", compact))
    digit_count = len(re.findall(r"\d", compact))
    operator_count = sum(1 for char in compact if char in FORMULA_SIGNS or char in {"×", "÷", "±"})
    formula_ratio = (latin_count + digit_count + operator_count) / max(1, len(compact))
    has_anchor = operator_count > 0 or has_digit_var

    if cjk_count == 0 and formula_ratio >= 0.35:
        return "formula"
    if cjk_count <= 1 and has_anchor and formula_ratio >= 0.45:
        return "formula"
    if cjk_count > 0 and has_anchor:
        return "hybrid"
    if cjk_count > 0 and formula_ratio >= 0.55:
        return "hybrid"
    return "formula"


@dataclass(slots=True)
class ScienceNormalization:
    text: str
    subject: str
    tokens: list[OCRToken]
    risk_flags: list[str]
    alternatives: list[str]
    metadata: dict


def normalize_science_text(
    text: str,
    subject_hint: str = "auto",
    formula_candidate: str = "",
) -> ScienceNormalization:
    subject = infer_subject(text, subject_hint)
    working = (text or "").strip().translate(SUPERSCRIPT_TRANSLATION)
    original = working
    working = _normalize_prime(working)
    working = _normalize_math_functions(working, subject)
    working = _normalize_units(working, subject)
    working = _normalize_chemistry(working, subject)
    if formula_candidate:
        working = _borrow_formula_hints(working, formula_candidate, subject)
    working = _normalize_symbols(working)
    tokens = tokenize_science_text(working, subject)
    risk_flags: list[str] = []
    if working != original:
        risk_flags.append("normalized_symbols")
    if subject == "chemistry" and any("^" in token.text for token in tokens):
        risk_flags.append("chemistry_charge_detected")
    return ScienceNormalization(
        text=working,
        subject=subject,
        tokens=tokens,
        risk_flags=risk_flags,
        alternatives=[candidate for candidate in [text.strip(), formula_candidate.strip()] if candidate and candidate.strip() != working],
        metadata={
            "subject": subject,
            "token_count": len(tokens),
        },
    )


def tokenize_science_text(text: str, subject: str) -> list[OCRToken]:
    tokens: list[OCRToken] = []
    for match in TOKEN_PATTERN.finditer(text):
        value = match.group(0)
        kind = classify_token(value, subject)
        tokens.append(OCRToken(text=value, kind=kind, normalized=value))
    if not tokens and text.strip():
        tokens.append(OCRToken(text=text.strip(), kind=classify_token(text.strip(), subject), normalized=text.strip()))
    return tokens


def infer_subject(text: str, subject_hint: str = "auto") -> str:
    normalized_hint = (subject_hint or "").strip().lower()
    if normalized_hint in {"math", "mathematics", "数学"}:
        return "math"
    if normalized_hint in {"physics", "物理"}:
        return "physics"
    if normalized_hint in {"chemistry", "化学"}:
        return "chemistry"
    if any(keyword in text for keyword in CHEMISTRY_KEYWORDS) or re.search(r"\b(?:Na|Cl|CH|CO|SO|H2|O2|N2)\b", text):
        return "chemistry"
    if any(keyword in text for keyword in PHYSICS_KEYWORDS) or any(unit in text for unit in PHYSICS_UNITS):
        return "physics"
    return "math" if re.search(r"[A-Za-z]", text) else "unknown"


def classify_token(value: str, subject: str) -> str:
    if subject == "chemistry" and re.fullmatch(r"[A-Z][A-Za-z0-9^+\-()]*", value):
        return "chemistry_formula"
    if subject in {"math", "physics"} and value in MATH_FUNCTIONS:
        return "math_function"
    if subject == "physics" and any(unit == value or value.startswith(unit) for unit in PHYSICS_UNITS):
        return "physics_unit"
    if re.fullmatch(r"\d+\.\d+|\d+", value):
        return "number"
    if re.fullmatch(r"[+\-*/=(){}\[\]^_]+", value):
        return "operator"
    if re.fullmatch(r"[\u4e00-\u9fff]+", value):
        return "cjk"
    return "text"


_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}

# Common LaTeX commands that formula OCR engines are expected to produce.
# If a candidate text contains backslash-commands NOT in this set, it is a
# signal that the engine may have hallucinated garbage.
_VALID_LATEX_COMMANDS = frozenset({
    "frac", "dfrac", "tfrac", "binom", "sqrt",
    "sum", "int", "oint", "prod", "coprod",
    "lim", "ln", "log", "exp",
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh",
    "max", "min", "sup", "inf", "arg", "det", "dim", "ker", "deg",
    "cdot", "times", "div", "pm", "mp", "ast", "star", "circ", "bullet",
    "leq", "geq", "neq", "le", "ge", "ne", "approx", "equiv", "cong", "sim", "propto",
    "infty", "partial", "nabla", "hbar", "ell",
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi",
    "pi", "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon",
    "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    "left", "right", "mathrm", "mathbf", "mathit", "mathcal", "text", "textbf",
    "begin", "end", "vec", "hat", "bar", "dot", "ddot", "tilde", "widehat", "widetilde",
    "overline", "underline", "overrightarrow", "overleftarrow",
    "substack", "stackrel", "underset", "overset",
    "angle", "perp", "parallel", "triangle", "angle",
    "in", "notin", "ni", "subset", "supset", "subseteq", "supseteq",
    "cup", "cap", "setminus", "emptyset", "varnothing",
    "forall", "exists", "nexists",
    "rightarrow", "leftarrow", "to", "gets", "mapsto",
    "Rightarrow", "Leftarrow", "Leftrightarrow", "iff",
    "leftrightarrow", "rightleftharpoons", "xrightarrow", "xleftarrow",
    "degree", "circ", "prime",
    "quad", "qquad", ",", ";", "!", ":", " ",
    "displaystyle", "textstyle", "scriptstyle",
    "cancel", "bcancel", "xcancel",
    "underbrace", "overbrace",
})


def brackets_balanced(text: str) -> bool:
    """Return True if all bracket types ``() [] {}`` are balanced in *text*."""
    stack: list[str] = []
    for char in text:
        if char in _BRACKET_PAIRS:
            stack.append(char)
        elif char in _BRACKET_PAIRS.values():
            if not stack:
                return False
            opener = stack.pop()
            if _BRACKET_PAIRS[opener] != char:
                return False
    return not stack


def score_formula_structure(text: str) -> float:
    """Score the structural validity of a formula / LaTeX string (0.0-1.0).

    The score combines three cheap heuristic checks:

    1. **Bracket balance** (0.4) – unbalanced ``()[]{}`` is a strong sign of
       a broken formula.
    2. **LaTeX command validity** (0.3) – if the text contains backslash
       commands, the fraction of *known* commands contributes to the score.
       Unknown commands suggest hallucinated garbage.
    3. **Character sanity** (0.3) – reasonable length and no pathological
       character repetition.
    """
    stripped = (text or "").strip()
    if not stripped:
        return 0.0

    score = 0.0

    # 1. Bracket balance
    if brackets_balanced(stripped):
        score += 0.4
    else:
        score += 0.1

    # 2. LaTeX command validity
    commands = re.findall(r"\\([a-zA-Z]+)", stripped)
    if commands:
        valid = sum(1 for cmd in commands if cmd in _VALID_LATEX_COMMANDS)
        score += 0.3 * (valid / len(commands))
    else:
        # No LaTeX commands – could be plain formula text like "x^2+1=0"
        score += 0.2

    # 3. Character sanity
    if 1 <= len(stripped) <= 500:
        score += 0.15
    if not re.search(r"(.)\1{9,}", stripped):
        score += 0.15

    return round(min(1.0, score), 4)


def normalize_formula_text(text: str) -> str:
    """Normalize formula text for cross-variant consistency comparison.

    Strips whitespace and removes cosmetic LaTeX formatting differences
    (``\\left``, ``\\right``, spacing commands, font wrappers) so that
    ``\\left(x+1\\right)`` and ``(x+1)`` are treated as identical.
    """
    normalized = re.sub(r"\s+", "", text or "")
    # Remove common LaTeX formatting that doesn't change semantics
    for token in (r"\\left", r"\\right", r"\\,", r"\\;", r"\\!", r"\\:", r"\\quad", r"\\qquad"):
        normalized = re.sub(token, "", normalized)
    for wrapper in (r"\\mathrm", r"\\mathbf", r"\\mathit", r"\\mathcal", r"\\text", r"\\textbf"):
        normalized = re.sub(wrapper, "", normalized)
    normalized = normalized.lower()
    return normalized


def _normalize_prime(text: str) -> str:
    return re.sub(r"([A-Za-z])[\u2019\u2032`]", r"\1'", text)


def _normalize_math_functions(text: str, subject: str) -> str:
    if subject not in {"math", "physics"}:
        return text
    normalized = re.sub(r"\b(?:In|1n)\s*\(", "ln(", text)
    normalized = re.sub(r"\b5in\b", "sin", normalized)
    normalized = re.sub(r"\bc0s\b", "cos", normalized, flags=re.IGNORECASE)
    return normalized


def _normalize_units(text: str, subject: str) -> str:
    if subject not in {"math", "physics"}:
        return text
    normalized = re.sub(r"(?<![A-Za-z])((?:c|d|k|m)?m)([23])(?!\d)", r"\1^\2", text)
    normalized = re.sub(r"(m/s)([23])(?!\d)", r"\1^\2", normalized)
    normalized = re.sub(r"(kg/m)([23])(?!\d)", r"\1^\2", normalized)
    normalized = normalized.replace("m^3/s^2", "m^3/s^2")
    return normalized


def _normalize_chemistry(text: str, subject: str) -> str:
    normalized = text
    if subject != "chemistry":
        return normalized
    normalized = normalized.replace("-->", "→").replace("->", "→").replace("<=>", "⇌")
    normalized = re.sub(r"([A-Z][a-z]?)(\d)([+\-])$", r"\1^\2\3", normalized)
    normalized = re.sub(r"([A-Z][A-Za-z0-9()]*?)(\d)([+\-])$", r"\1^\2\3", normalized)
    return normalized


def _borrow_formula_hints(text: str, formula_candidate: str, subject: str) -> str:
    normalized = text
    if subject in {"math", "physics"} and "^" in formula_candidate:
        for base, exponent in re.findall(r"([A-Za-z/]+)\^(\d+)", formula_candidate):
            normalized = re.sub(rf"\b{re.escape(base)}{re.escape(exponent)}\b", f"{base}^{exponent}", normalized)
    if subject == "chemistry" and "→" in formula_candidate and "→" not in normalized:
        normalized = normalized.replace("->", "→")
    return normalized


def _normalize_symbols(text: str) -> str:
    normalized = text
    normalized = normalized.replace("×", "*").replace("÷", "/")
    normalized = normalized.replace("（", "(").replace("）", ")")
    normalized = normalized.replace("【", "[").replace("】", "]")
    normalized = normalized.replace("，", ",").replace("：", ":")
    normalized = normalized.replace("．", ".").replace("·", "·")
    return normalized
