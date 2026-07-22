# DocVeriFy — Robust Document Field Extraction via LoRA-Fine-Tuned VLM

A research-oriented project applying LoRA fine-tuning to a small open-weight
Vision-Language Model (Qwen2-VL-2B-Instruct) for structured field extraction
from identity documents and invoices, with a custom evaluation harness that
measures robustness under real-world scan degradations rather than relying
on a single clean-validation accuracy number.

## Why this project

Built specifically to demonstrate hands-on VLM fine-tuning, evaluation
design, and document-intelligence experience — the core skills for
research-first ML roles in identity verification / document AI
(e.g. fraud detection, OCR enhancement, forgery detection use cases).

## Pipeline

1. **Synthetic data generation** (`scripts/generate_synthetic_docs.py`)
   500 synthetic ID cards and invoices with full ground-truth field
   annotations (name, DOB, ID number, address, invoice amounts, tax ID,
   etc.) — no real PII, no copyrighted templates.

2. **Degradation / adversarial split** (`scripts/degrade.py`)
   Each clean document is degraded across 6 real-world conditions x 3
   severities (18 variants per document): Gaussian blur, rotation/skew,
   JPEG compression artifacts, sensor noise, specular glare, low contrast.
   This is the "beyond clean validation" benchmark.

3. **LoRA fine-tuning** (`scripts/train_lora.py`)
   Fine-tunes Qwen2-VL-2B-Instruct via PEFT/LoRA (r=16) on a VQA-style
   field-extraction task, with loss masked to the answer span only.
   Designed to run on Colab/Kaggle free-tier GPU (needs HF Hub access).

4. **Inference** (`scripts/infer.py`)
   Runs the fine-tuned adapter over both clean and degraded splits,
   producing predictions in the format the eval harness expects.

5. **Evaluation harness** (`scripts/evaluate.py`)
   Reports Exact Match and Character Error Rate on clean vs. degraded
   splits, a **Robustness Gap** metric (clean EM − degraded EM), and a
   full breakdown by degradation type x severity — so failure modes are
   visible, not just an aggregate score.

## Status

Steps 1, 2, and 5 are built and verified end-to-end in this environment
(500 synthetic documents generated, 720+ degraded variants produced, eval
harness smoke-tested on a baseline predictor — see `outputs/eval_report.json`).

Steps 3 and 4 (actual LoRA training + inference) require Hugging Face Hub
access and a GPU — run them on Colab or Kaggle:

```bash
!pip install -q transformers accelerate peft bitsandbytes
!git clone <your-repo-url> docverify
%cd docverify/scripts
!python generate_synthetic_docs.py     # or upload the pre-generated data/ folder
!python degrade.py                     # full run, no limit arg, for ~9000 degraded images
!python train_lora.py --epochs 3
!python infer.py
!python evaluate.py --predictions ../outputs/predictions.jsonl
```

## Sample result format (once trained)

```
CLEAN SPLIT
  Exact Match: 0.XX   Avg CER: 0.0X

DEGRADED SPLIT (overall)
  Exact Match: 0.XX   Avg CER: 0.XX

ROBUSTNESS GAP: 0.XX

BREAKDOWN BY DEGRADATION TYPE x SEVERITY
  gaussian_blur   severe   EM: 0.XX  CER: 0.XX
  glare           severe   EM: 0.XX  CER: 0.XX
  ...
```

## Possible extensions

- Compare LoRA vs. full fine-tuning vs. zero-shot base model as ablation
- Add preference-alignment (DPO) pass to penalize hallucinated fields
- Extend to real scanned-document datasets (FUNSD, DocVQA) once the
  synthetic pipeline is validated
- Add adversarial text perturbations (e.g. OCR-confusable characters) on
  top of visual degradations
