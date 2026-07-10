# AI Wrongbook Demo

Teacher-facing demo for an AI homework diagnosis and wrongbook workflow.

## Quick Start

```bash
make install
make demo-data
make run-api
make run-web
```

- API: http://localhost:8000
- Web: http://localhost:3000
- OCR mode: mock by default
- Grading mode: mock by default

## Local OCR

The demo keeps `OCR_MODE=mock` by default so it can run without large model
downloads. To use local handwriting recognition:

```bash
cd apps/api
python -m pip install -e ".[ocr]"
```

Then set:

```bash
OCR_MODE=vl
MATH_OCR_MODE=hmer
OCR_FORMULA_FALLBACK_MODE=hmer
OCR_PREPROCESS_MODE=auto
OCR_DEVICE=gpu:0
OCR_ENABLE_HPI=false
OCR_VL_ENGINE=paddle
OCR_MODEL_ROOT=./data/models/ocr/paddle
FORMULA_MODEL_ROOT=./data/models/ocr/formula
OCR_REVIEW_CONFIDENCE=0.75
```

- `OCR_MODE=vl` is the recommended default for this repo now. Dense handwritten
  note pages can bypass question-structured OCR and go straight to VL page
  parsing.
- `OCR_MODE=local` still routes general Chinese/English/digit handwriting
  crops to classic PaddleOCR if you want the lighter path.
- `OCR_PREPROCESS_MODE=auto` crops white margins, normalizes contrast, and
  upscales small answer regions before OCR.
- `OCR_DEVICE=gpu:0` forces Paddle OCR pipelines onto the first GPU. Use
  `cpu` to force CPU or leave it empty / set `auto` to use Paddle defaults.
- `OCR_ENABLE_HPI=false` leaves PaddleX high-performance inference disabled by
  default. On Windows this is safer unless you move the OCR runtime into Docker
  or WSL.
- `MATH_OCR_MODE=hmer` reserves formula-style question types
  (`math_formula`, `formula`, `proof_with_formula`) for PaddleOCR
  PP-FormulaNet/LaTeX OCR. Aliases: `mathhandwriting`, `paddle_formula`.
- `OCR_MODEL_ROOT` keeps downloaded local OCR model files inside this project.
  By default the API uses `data/models/ocr/paddle`.
- `FORMULA_MODEL_ROOT` keeps downloaded formula OCR model files inside this
  project. By default HMER uses `data/models/ocr/formula/paddle_formula`.
- Low-confidence OCR results are marked for teacher review before the wrongbook
  is finalized.

## GPU Runtime

This repo now supports explicit Paddle device selection through `OCR_DEVICE`.
For this Windows workstation, the working setup is:

```bash
python -m pip uninstall -y paddlepaddle
python -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
```

Quick verification:

```bash
python -c "import paddle; print(paddle.device.get_device()); print(paddle.device.is_compiled_with_cuda())"
```

Expected output is `gpu:0` and `True`.

To test a local image and write OCR text to JSON:

```bash
python scripts/run_local_ocr.py data/demo/scans/test.png
```

The default output is `data/demo/generated/ocr_outputs/test_text.json`.

To test a formula crop with HMER/PP-FormulaNet LaTeX OCR:

```bash
python scripts/run_local_ocr.py data/demo/scans/test02.jpg --mode formula --crop 355,518,570,55 --output data/demo/generated/ocr_outputs/test02_formula_hmer.json
```

The crop format is `x,y,w,h`. The cropped image is saved next to the JSON under
`data/demo/generated/ocr_outputs/crops/`.

For comparison, pix2tex is still available:

```bash
python scripts/run_local_ocr.py data/demo/scans/test02.jpg --mode formula --formula-engine pix2tex --crop 355,518,570,55
```

To render a formula OCR result as a PDF preview:

```bash
python scripts/render_formula_pdf.py data/demo/generated/ocr_outputs/test02_formula_hmer_hand_line1.json --output data/demo/generated/ocr_outputs/test02_formula_hmer_hand_line1.pdf
```

For handwritten formulas, use a tight single-line or segment crop. Long
multi-step derivations should be split around arrows such as `=>` before OCR.
If vertical bars like `|a|` are confused with brackets, try preserving the
original color image and only upscaling/sharpening it:

```bash
python scripts/run_local_ocr.py data/demo/scans/test02.jpg --mode formula --crop 165,675,795,47 --preprocess upscale --output data/demo/generated/ocr_outputs/test02_formula_hmer_hand_topline_upscale.json
```
