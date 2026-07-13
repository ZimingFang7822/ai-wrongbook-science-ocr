"""Create a deterministic, stratified OCR-region sample for independent visual review."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


TEXT_TYPES = {"page_header", "section_title", "question_no", "stem", "option", "answer", "sidebar", "page_block"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--scans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    crop_dir = args.output / "crops"
    crop_dir.mkdir(exist_ok=True)
    rng = random.Random(20260712)
    groups = defaultdict(list)
    for artifact in args.artifacts.glob("*/*_structured_ocr.json"):
        page = json.loads(artifact.read_text(encoding="utf-8"))
        image = Path(page.get("scan_path") or artifact.parent.name).name
        scan = args.scans / image
        for element in page["elements"]:
            patch = Path(str(element.get("image_patch") or ""))
            if not patch.is_file() and scan.is_file() and isinstance(element.get("bbox"), list) and len(element["bbox"]) == 4:
                left, top, right, bottom = map(int, element["bbox"])
                patch = crop_dir / f"{artifact.parent.name}_{element['element_id']}.png"
                with Image.open(scan) as source:
                    source.crop((left, top, right, bottom)).save(patch)
            prediction = str(element.get("ocr_text") or "").strip()
            # Formula/figure serialisations are evaluated by a dedicated parser, not plain-text CER.
            if element.get("type") not in TEXT_TYPES or not prediction or "$" in prediction or "<div" in prediction or not patch.is_file():
                continue
            # Treat low-confidence/risky content as its own stratum, so it cannot be masked by easy print.
            quality = "risky" if element.get("need_human_check") or element.get("risk_flags") else "clean"
            groups[(str(element.get("source", "unknown")), quality)].append({
                "image": image, "element_id": element["element_id"], "type": element.get("type"),
                "source": element.get("source"), "quality_stratum": quality,
                "prediction": prediction, "patch": str(patch),
            })

    sample = []
    for key in sorted(groups):
        candidates = groups[key]
        rng.shuffle(candidates)
        sample.extend(candidates[: args.per_source])
    rng.shuffle(sample)
    for index, row in enumerate(sample, 1):
        row["audit_id"] = index
    (args.output / "vision_audit_manifest.json").write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render raw crops only: predictions stay in the JSON to reduce reviewer anchoring.
    for sheet_start in range(0, len(sample), 12):
        rows = sample[sheet_start : sheet_start + 12]
        canvas = Image.new("RGB", (2200, 1800), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, row in enumerate(rows):
            x = 50 + (offset % 2) * 1100
            y = 40 + (offset // 2) * 295
            image = Image.open(row["patch"]).convert("RGB")
            image.thumbnail((1000, 235))
            image = ImageOps.pad(image, (1000, 235), color="white", method=Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 30))
            draw.text((x, y), f"#{row['audit_id']}  {row['source']} / {row['type']} / {row['quality_stratum']}", fill="black")
        canvas.save(args.output / f"vision_audit_sheet_{sheet_start // 12 + 1:02d}.png")
    print(f"sampled {len(sample)} regions in {len(groups)} strata")


if __name__ == "__main__":
    main()
