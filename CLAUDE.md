# CLAUDE.md — thoravis

Multi-label chest X-ray classifier (ViT-B/16 + MLP head, 15 sigmoid outputs, NIH ChestX-ray14) with OpenCV preprocessing, Grad-CAM, MC-dropout uncertainty, calibration utilities, a FastAPI inference service, TorchScript export, Docker image and a CheXpert Plus cross-dataset check. Portfolio/research project, not a medical device. See `README.md`, `MODEL_CARD.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No runtime Claude call.
- NEVER: claim clinical validity, diagnostic use or regulatory clearance. `MODEL_CARD.md` "Out of scope" governs.
- NEVER: quote a metric that is not in `README.md` / `MODEL_CARD.md` / a committed commit message. Test macro AUC 0.756 (patient-grouped) is the honest headline; val 0.795 is optimistically biased (used for checkpoint selection).
- NEVER: commit checkpoints (`models/*.pt` is gitignored), NIH/CheXpert images, `data/`, or generated `results/*`.
- NEVER: describe MLflow, DVC, a model registry or evaluation-science work as existing. They are planned, not built (roadmap P03 Feb 2027, P04 evaluation science); the repo has no `mlops/` directory and no mention of either in code.

## Commands
```
pip install -r requirements.txt                 # full env; requirements-api.txt = serving only
python -m unittest discover -s tests -v         # 68 tests, offline, tiny local ViT; same as CI
python -m src.train --subset 5000 --epochs 5 --batch_size 32
python -m src.train --epochs 20 --batch_size 64 --lr 2e-5 --early-stopping-patience 3
python -m src.predict --image x.png --checkpoint models/best_thoravis.pt [--uncertainty 20]
uvicorn src.api:app --port 8000                 # THORAVIS_CHECKPOINT, THORAVIS_VIT_CKPT env vars
python -m src.export --checkpoint models/best_thoravis.pt --out models/thoravis_traced.pt
python -m src.bbox_eval --checkpoint ... --image-root <dir>
python -m src.chexpert_eval --labels-csv ... --image-root ... --checkpoint ...
docker build -t thoravis . && docker run -p 8000:8000 -v /ABS/PATH/models:/app/models thoravis
```
CI: `.github/workflows/tests.yml` (branch `master`, Python 3.10, `unittest discover`). No lint step, no coverage gate.

## Layout
`src/` dataset, preprocessing, model, train, evaluate, gradcam, predict, api, export, bbox_eval, chexpert_{download,label,eval} · `tests/` (11 modules, `_helpers.make_tiny_vit_checkpoint`) · `notebooks/01_thoravis_full_pipeline.ipynb` · `Dockerfile`, `requirements*.txt` · `models/`, `results/`, `assets/` (`.gitkeep` only).

## Conventions
- Run modules with `python -m src.x` from the repo root; running `python src/x.py` breaks absolute `from src...` imports (commit 75eeb12).
- `src/__init__.py` eagerly imports training/eval modules, so even the API image needs scikit-learn and tqdm.
- Windows compatibility matters (author trains on Windows): CLI entrypoints force UTF-8 stdout/stderr; `XRayPreprocessor` builds CLAHE on demand so `num_workers > 0` can pickle the Dataset. `--num_workers` defaults to 2 (not 0).
- Seeding via `set_global_seed`; patient-grouped `GroupShuffleSplit` is the default split (`use_patient_grouping=True`); keep patient overlap at zero.
- Grad-CAM hooks the second-to-last ViT layer (`layer_index=-2`); the last layer yields an all-zero heatmap for a CLS-only head. Tests must assert non-degenerate heatmaps, not just [0,1] bounds.
- Per-class AUC skips columns without both positives and negatives (all-one columns made macro AUC NaN).
- Primary metric is macro AUC-ROC; calibration reported pooled and in the 0.4-0.9 band; per-class isotonic is the recommended calibrator.
- Secrets: none in code; Redivis OAuth is interactive in `chexpert_download.py`.

## Regulatory language
Model card framing only (Mitchell et al. format): intended use is portfolio/research; any future triage-aid use is explicitly unvalidated. No IEC 62304 / ISO 14971 claims in this repo.
