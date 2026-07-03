import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from src.services.document_processing.auto_partition import HybridPartitionDetector, PaddleOCRLineSource  # noqa: E402
from src.services.document_processing.doclayout import DocLayoutYoloBlockSource  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid auto partition on a scan image.")
    parser.add_argument("scan_path", help="Scan image to partition.")
    parser.add_argument("--questions", help="Comma-separated question numbers such as 1,2,3 or 24,25,26.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "demo" / "generated" / "partitions" / "manual"),
        help="Directory for JSON and overlay outputs.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "data" / "models" / "ocr" / "paddle"),
        help="Local Paddle cache root.",
    )
    parser.add_argument(
        "--layout-cache-dir",
        default=str(ROOT / "data" / "models" / "layout" / "doclayout_yolo"),
        help="Local DocLayout-YOLO cache root.",
    )
    parser.add_argument(
        "--layout-repo-dir",
        default=str(ROOT / "DocLayout-YOLO-main"),
        help="Local DocLayout-YOLO repository root.",
    )
    args = parser.parse_args()

    question_numbers = []
    if args.questions:
        question_numbers = [int(item.strip()) for item in args.questions.split(",") if item.strip()]

    detector = HybridPartitionDetector(
        ocr_source=PaddleOCRLineSource(cache_dir=args.cache_dir),
        layout_source=DocLayoutYoloBlockSource(
            cache_dir=args.layout_cache_dir,
            repo_dir=args.layout_repo_dir,
        ),
    )
    result = detector.partition(args.scan_path, expected_question_nos=question_numbers or None)
    artifacts = detector.save_debug_artifacts(args.scan_path, result, args.output_dir)

    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    print(json.dumps(artifacts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
