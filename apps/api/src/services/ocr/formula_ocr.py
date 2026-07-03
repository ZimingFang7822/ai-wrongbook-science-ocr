import os
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from PIL import Image

from src.services.ocr.base import OCRAdapter, OCRResult


PIX2TEX_RELEASE = "v0.0.1"
PIX2TEX_CHECKPOINTS = {
    "weights.pth": f"https://github.com/lukas-blecher/LaTeX-OCR/releases/download/{PIX2TEX_RELEASE}/weights.pth",
    "image_resizer.pth": f"https://github.com/lukas-blecher/LaTeX-OCR/releases/download/{PIX2TEX_RELEASE}/image_resizer.pth",
}


class Pix2TexOCRAdapter(OCRAdapter):
    mode = "pix2tex"

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        self._prepare_cache_dir()
        try:
            import pix2tex
            from munch import Munch
            from pix2tex.cli import LatexOCR
        except ImportError as exc:
            raise RuntimeError(
                "pix2tex is not installed. Install it with `pip install pix2tex` "
                "before setting MATH_OCR_MODE=pix2tex."
            ) from exc
        model_dir = Path(pix2tex.__file__).resolve().parent / "model"
        arguments = Munch({
            "config": str(model_dir / "settings" / "config.yaml"),
            "checkpoint": str(self._checkpoint_path()),
            "no_cuda": True,
            "no_resize": False,
        })
        self._ensure_checkpoints()
        self._model = LatexOCR(arguments)
        return self._model

    def _prepare_cache_dir(self) -> None:
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        warnings.filterwarnings("ignore", message="Pydantic serializer warnings:*")
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(self.cache_dir / "huggingface")
        os.environ["TORCH_HOME"] = str(self.cache_dir / "torch")
        os.environ["XDG_CACHE_HOME"] = str(self.cache_dir / ".cache")

    def _checkpoint_dir(self) -> Path:
        return (self.cache_dir or Path("data/models/ocr/formula/pix2tex")) / "checkpoints"

    def _checkpoint_path(self) -> Path:
        return self._checkpoint_dir() / "weights.pth"

    def _ensure_checkpoints(self) -> None:
        checkpoint_dir = self._checkpoint_dir()
        missing = [name for name in PIX2TEX_CHECKPOINTS if not (checkpoint_dir / name).exists()]
        if not missing:
            return

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError(
                "requests is required to download pix2tex checkpoints into the project model directory."
            ) from exc

        for name in missing:
            target = checkpoint_dir / name
            temp_target = target.with_suffix(target.suffix + ".part")
            with requests.get(PIX2TEX_CHECKPOINTS[name], stream=True, timeout=60) as response:
                response.raise_for_status()
                with temp_target.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)
            temp_target.replace(target)

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        image = Image.open(image_path)
        text = str(self._load()(image)).strip()
        return OCRResult(text=text, confidence=0.8 if text else 0)


class PaddleFormulaOCRAdapter(OCRAdapter):
    mode = "hmer"

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        model_name: str = "PP-FormulaNet_plus-M",
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        self._prepare_cache_dir()
        try:
            from paddleocr import FormulaRecognition
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR formula recognition is not installed. Install it with "
                "`pip install paddleocr ftfy` before setting MATH_OCR_MODE=hmer."
            ) from exc
        with _quiet_paddle_output():
            self._model = FormulaRecognition(model_name=self.model_name)
        return self._model

    def _prepare_cache_dir(self) -> None:
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        warnings.filterwarnings("ignore", message="No ccache found.*")
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(self.cache_dir / "paddlex")
        os.environ["PADDLE_HOME"] = str(self.cache_dir / "paddle_home")
        os.environ["HOME"] = str(self.cache_dir)
        os.environ["USERPROFILE"] = str(self.cache_dir)

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        with _quiet_paddle_output():
            output = self._load().predict(str(path))
        text = _extract_formula_text(output)
        return OCRResult(text=text, confidence=0.8 if text else 0)


class TexifyOCRAdapter(OCRAdapter):
    mode = "texify"

    def recognize(self, image_path: str | Path, context: dict | None = None) -> OCRResult:
        raise RuntimeError(
            "Texify support is reserved but not wired yet. Use MATH_OCR_MODE=pix2tex "
            "for formula OCR, or MATH_OCR_MODE=none for PaddleOCR-only recognition."
        )


def _extract_formula_text(output) -> str:
    formulas: list[str] = []

    def visit(value) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            formula = value.get("rec_formula")
            if formula:
                formulas.append(str(formula).strip())
                return
            json_value = value.get("json")
            if isinstance(json_value, dict):
                visit(json_value)
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple)):
            for child in value:
                visit(child)

    visit(output)
    return "\n".join(formula for formula in formulas if formula).strip()


@contextmanager
def _quiet_paddle_output():
    with Path(os.devnull).open("w") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield
