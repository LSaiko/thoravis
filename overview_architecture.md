# Architecture overview — thoravis

## Purpose
Train and serve a multi-label thoracic pathology classifier on NIH ChestX-ray14 (15 labels), and measure it honestly: held-out test AUC, calibration, localisation against radiologist boxes, and one external dataset. Research/portfolio; not a medical device.

## Data flow
```
HF dataset alkzar90/NIH-Chest-X-ray-dataset (image-classification config)
  -> dataset.get_dataloaders: patient ID recovered by row position vs NIH metadata CSV,
     GroupShuffleSplit train/val (no patient straddles), NIH test partition held out
  -> preprocessing.XRayPreprocessor: resize 224, CLAHE, bilateral filter, ImageNet normalise
  -> model.ThoraVisClassifier: ViT-B/16 (google/vit-base-patch16-224-in21k)
     + LayerNorm -> Linear(768,256) -> GELU -> Dropout(0.3) -> Linear(256,15)
  -> train.ThoraVisTrainer: WeightedBCELoss (inverse class frequency), AMP on CUDA,
     early stopping on val macro AUC, checkpoint
  -> evaluate: per-class AUC, ECE, reliability diagram, temperature / isotonic (per-class) calibration
  -> gradcam.GradCAMViT (layer -2) -> overlay_heatmap ; bbox_eval (pointing game vs NIH boxes)
  -> predict CLI | api (FastAPI) | export (TorchScript, eager-vs-traced parity check)
  -> chexpert_download/label/eval: CheXpert Plus validation split, labels derived with CheXbert, 8 shared labels
```

## Module map
| Path | Role |
|---|---|
| `src/dataset.py` | HF + PyTorch dataset wrapper, `PATHOLOGY_LABELS`, seeding, dataloaders, patient grouping |
| `src/preprocessing.py` | OpenCV pipeline and heatmap overlay |
| `src/model.py` | `ThoraVisClassifier` (incl. `predict_with_uncertainty`, MC dropout), `WeightedBCELoss` |
| `src/train.py` | Trainer and CLI (AMP, early stopping, `--num_workers`) |
| `src/evaluate.py` | AUC table, PR/F1, ECE, reliability plot, `fit_temperature`, `fit_isotonic_calibration(per_class=)` |
| `src/gradcam.py`, `src/bbox_eval.py` | Explainability and its validation |
| `src/predict.py`, `src/api.py`, `src/export.py` | Inference CLI; `/health`, `/predict`, `/predict/gradcam`; TorchScript |
| `src/chexpert_*.py` | External validation tooling |
| `Dockerfile` | CPU-only image on `python:3.11-slim`; checkpoint mounted, not baked in |
| `tests/` | 68 `unittest` tests, offline with a tiny random ViT |

## Key decisions (reasoning visible in history)
- **Grad-CAM layer -2** (6a2af3e): last-layer patch tokens have zero gradient path to a CLS-only head (0/196 nonzero vs 154/196 at layer -2); old tests passed because they only checked bounds.
- **Report test, not just val** (6a2af3e): val picks the checkpoint, so val 0.795 vs test 0.756 is shown side by side.
- **Patient-grouped split** (f8b5141): row order verified to match NIH metadata at patient level; retrain moved test macro AUC 0.753 -> 0.756, so no visible leak inflation (one run only).
- **Per-class isotonic calibration** (c8fadd3): pooled isotonic lost to temperature scaling; per-class gave in-band (0.4-0.9) ECE 0.0627 vs 0.1660.
- **CPU-only Docker with `requirements-api.txt`** (9dbbbc6): default torch wheel pulled CUDA runtime and made the image 11 GB; now ~3 GB per README.
- **Export parity check**: TorchScript is saved only if eager and traced outputs match.
- **Run as modules** and CLAHE-on-demand: fixes found when running on real data on Windows (75eeb12).

## Constraints
Python 3.10+ (CI), 3.11 in Docker. `datasets>=2.18,<4.0` because the HF dataset uses a loading script. Checkpoint (~350 MB) is not in git. Training reported on a single RTX 5060 (~2.7 h, early stopped).

## Known limitations
- Single-institution labels, NLP-mined from reports; no demographic/fairness analysis possible from the config used.
- Grad-CAM localisation: pooled pointing-game 0.125 vs center baseline 0.215; beats baseline on 4 of 8 pathologies; evidence of some signal only.
- MC-dropout variance comes only from the head's dropout layer.
- CheXpert Plus check (commit 2e6caa4 message): macro AUC 0.8488 over 6 scoreable pathologies on a 234-image split; Pneumonia 1.0 is from 1 positive. README and MODEL_CARD still call cross-dataset validation "unattempted"; the commit message references a `to_do.md` that is not in the repo. I did not re-run any numbers; all metrics here are copied from README/MODEL_CARD/commit messages.
- CI has no lint or coverage gate; `bbox_eval` is validated by a real run, not a unit test.

## Planned, not built
- MLflow experiment tracking and model registry, DVC data lineage, and gated promotion via ml-samd-validator (portfolio roadmap P03, Feb 2027; prompt file exists outside the repo). Nothing of this exists in the code today.
- Evaluation science (P04, roadmap window Apr-May 2027). Not started.

## Regulatory framing (as used by the repo)
Only the model card: intended use, out-of-scope uses, ethical considerations. No device-regulation claims.
