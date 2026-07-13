"""Evaluate batch OCR artifacts without requiring a hand-labelled dataset.

The report deliberately keeps *pipeline health* separate from *text accuracy*:

* pipeline measures are calculated from every structured-OCR artifact;
* text accuracy is calculated only when a reference file is provided.  The
  reference may be a small, independently transcribed vision-audit sample.

Usage:
  .venv\\Scripts\\python scripts\\audit_batch_ocr.py \
    --scans data/demo/scans/test --artifacts data/demo/generated/batch_test \
    --output data/demo/generated/batch_test/evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TEXT_TYPES = {"page_header", "section_title", "question_no", "stem", "option", "answer", "sidebar", "page_block"}


def normalise(text: str) -> str:
    """Normalise superficial typography; preserves every meaningful character."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"^\s*#{1,6}\s*", "", text)  # Markdown heading emitted by VL
    text = text.translate(str.maketrans({
        "，": ",", "。": ".", "：": ":", "；": ";", "（": "(", "）": ")",
        "“": '"', "”": '"', "‘": "'", "’": "'", "−": "-", "×": "x",
    }))
    return re.sub(r"\s+", "", text)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if not total:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return centre - half, centre + half


def canonical_stem(path_or_name: str) -> str:
    """Resolve renamed output folders such as `失败IMG_3053` to `img_3053`."""
    stem = Path(path_or_name).stem.lower()
    for prefix in ("失败干扰太大", "干扰多未被分到结构化ocr", "丢图", "失败"):
        stem = stem.removeprefix(prefix)
    return stem


def load_pages(artifacts: Path) -> tuple[list[dict[str, Any]], list[str]]:
    pages, bad_files = [], []
    for path in artifacts.glob("*/*_structured_ocr.json"):
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(body.get("elements"), list):
                raise ValueError("missing elements list")
        except (OSError, ValueError, json.JSONDecodeError) as error:
            bad_files.append(f"{path}: {error}")
            continue
        body["_artifact"] = str(path)
        pages.append(body)
    return pages, bad_files


def load_references(path: Path | None) -> dict[tuple[str, str], str]:
    """Reference JSON format: [{"image": "IMG_3050.jpg", "element_id": "...", "text": "..."}]."""
    if path is None:
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))
    references = {}
    for row in rows:
        key = (canonical_stem(str(row["image"])), str(row["element_id"]))
        references[key] = str(row["text"])
    return references


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scans", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, help="optional independently transcribed vision-audit JSON")
    parser.add_argument("--exclude-scan", action="append", default=[], help="scan filename/stem intentionally excluded from evaluation; may repeat")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    raw_scans = {canonical_stem(p.name): p.name for p in args.scans.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    excluded = {canonical_stem(name) for name in args.exclude_scan}
    excluded_names = [raw_scans[key] for key in sorted(excluded & set(raw_scans))]
    scans = {key: name for key, name in raw_scans.items() if key not in excluded}
    pages, bad_files = load_pages(args.artifacts)
    refs = load_references(args.references)

    # The persisted scan path is authoritative, with directory-name fallback for old artifacts.
    processed: dict[str, dict[str, Any]] = {}
    duplicate_pages = []
    for page in pages:
        scan_name = page.get("scan_path") or Path(page["_artifact"]).parent.name
        key = canonical_stem(str(scan_name))
        if key in processed:
            duplicate_pages.append(key)
        processed[key] = page

    all_elements = [element for page in pages for element in page["elements"]]
    text_elements = [e for e in all_elements if e.get("type") in TEXT_TYPES]
    nonempty_text = [e for e in text_elements if normalise(str(e.get("ocr_text", "")))]
    risk_flags = Counter(flag for e in all_elements for flag in (e.get("risk_flags") or []))
    source_counts = Counter(str(e.get("source", "unknown")) for e in all_elements)
    type_counts = Counter(str(e.get("type", "unknown")) for e in all_elements)
    confidences = [float(e["confidence"]) for e in all_elements if isinstance(e.get("confidence"), (int, float))]
    reviews = sum(bool(e.get("need_human_check")) for e in all_elements)

    sample_rows = []
    char_errors = char_total = exact = 0
    for page in pages:
        image = canonical_stem(str(page.get("scan_path") or Path(page["_artifact"]).parent.name))
        for element in page["elements"]:
            key = (image, str(element.get("element_id", "")))
            if key not in refs:
                continue
            prediction, reference = normalise(str(element.get("ocr_text", ""))), normalise(refs[key])
            distance = levenshtein(prediction, reference)
            char_errors += distance
            char_total += len(reference)
            exact += prediction == reference
            sample_rows.append({
                "image": image, "element_id": key[1], "type": element.get("type"),
                "source": element.get("source"), "prediction": prediction, "reference": reference,
                "edit_distance": distance, "exact": prediction == reference,
            })

    coverage = len(set(scans) & set(processed)) / len(scans) if scans else 0
    report: dict[str, Any] = {
        "scope": {"scan_images": len(scans), "artifact_pages": len(pages), "evaluated_at": "offline artifact audit"},
        "pipeline_health": {
            "page_coverage": coverage,
            "matched_pages": len(set(scans) & set(processed)),
            "unmatched_scans": [scans[key] for key in sorted(set(scans) - set(processed))],
            "orphan_artifact_pages": sorted(set(processed) - set(scans)),
            "duplicate_pages": sorted(set(duplicate_pages)), "invalid_artifacts": bad_files,
            "elements": len(all_elements), "text_elements": len(text_elements),
            "nonempty_text_rate": len(nonempty_text) / len(text_elements) if text_elements else 0,
            "human_review_rate": reviews / len(all_elements) if all_elements else 0,
            "mean_model_confidence": mean(confidences) if confidences else None,
            "median_model_confidence": median(confidences) if confidences else None,
            "element_type_counts": dict(type_counts), "source_counts": dict(source_counts),
            "risk_flag_counts": dict(risk_flags),
        },
        "reference_accuracy": None,
    }
    if sample_rows:
        exact_low, exact_high = wilson_interval(exact, len(sample_rows))
        report["reference_accuracy"] = {
            "reference_type": "independent vision transcription (pseudo-ground-truth, not human gold labels)",
            "sample_size": len(sample_rows), "exact_match_rate": exact / len(sample_rows),
            "exact_match_95ci": [exact_low, exact_high],
            "cer": char_errors / char_total if char_total else None,
            "character_accuracy": 1 - char_errors / char_total if char_total else None,
            "reference_characters": char_total,
        }

    (args.output / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "reference_comparisons.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image", "element_id", "type", "source", "prediction", "reference", "edit_distance", "exact"])
        writer.writeheader(); writer.writerows(sample_rows)

    lines = ["# OCR 批量评估", "", "## 结论边界", "", "流水线指标覆盖全量；文字正确率只来自独立视觉转写样本，属于伪标注估计，不能替代人工金标准。", "", "## 流水线健康度", "", f"- 页面覆盖率：{coverage:.1%}（{len(set(scans) & set(processed))}/{len(scans)}）", f"- 非空文本率：{report['pipeline_health']['nonempty_text_rate']:.1%}", f"- 需复核元素占比：{report['pipeline_health']['human_review_rate']:.1%}", f"- 模型置信度均值 / 中位数：{report['pipeline_health']['mean_model_confidence']:.3f} / {report['pipeline_health']['median_model_confidence']:.3f}", ""]
    if report["reference_accuracy"]:
        a = report["reference_accuracy"]
        lines += ["## 视觉伪标注准确率", "", f"- 样本：{a['sample_size']} 个文本区域，{a['reference_characters']} 个字符", f"- 严格完全匹配率：{a['exact_match_rate']:.1%}（95% CI {a['exact_match_95ci'][0]:.1%}–{a['exact_match_95ci'][1]:.1%}）", f"- 字符错误率（CER）：{a['cer']:.2%}", f"- 字符准确率：{a['character_accuracy']:.2%}", ""]
    (args.output / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
