# Changelog — thoravis

Dates are commit dates from git history. Format follows [Keep a Changelog](https://keepachangelog.com/). `src/__init__.py` declares `__version__ = "1.0.0"`; no tags exist.

## [Unreleased]
- License: change copyright holder in `LICENSE` from "ThoraVis" to "LSaiko" (MIT text otherwise unchanged) so GitHub detects the license.
- Docs: add `CLAUDE.md`, `overview_architecture.md`, this changelog (branch `docs/standard-docs`).

## 2026-09-18
### Added
- CheXpert Plus labelling and cross-dataset evaluation: `chexpert_download.py` (Redivis), `chexpert_label.py` (CheXbert-derived labels from reports), `chexpert_eval.py` (8 shared labels) with `tests/test_chexpert_eval.py`. Commit message reports macro AUC 0.8488 over 6 scoreable pathologies on a 234-image split (2e6caa4).

## 2026-09-13
### Added
- Per-class isotonic calibration (`fit_isotonic_calibration(..., per_class=True)`): test ECE 0.0118 overall, 0.0627 in the 0.4-0.9 band (c8fadd3).
- Patient-grouped splitting (`GroupShuffleSplit`, default), `--early-stopping-patience`, pooled isotonic calibration (f8b5141).
- `src/bbox_eval.py` (Grad-CAM vs 984 NIH boxes), MC-dropout uncertainty, `MODEL_CARD.md`, first held-out test evaluation (6a2af3e).
### Fixed
- Grad-CAM produced an all-zero heatmap by hooking the last ViT layer; now hooks layer -2, with a non-degeneracy test. README usage example corrected (6a2af3e).

## 2026-09-12
### Added
- FastAPI inference service, TorchScript export with parity check, CPU Dockerfile, `requirements-api.txt` (9dbbbc6).
- AMP training, `--num_workers`, ECE / reliability diagram / temperature scaling, `collect_logits` (75eeb12).
- Test suite, reproducibility seeding, `predict.py` CLI, GitHub Actions CI (216db41).
### Changed
- CI actions bumped to clear the Node 20 deprecation warning (cf3ec25).
### Fixed
- Per-class AUC NaN from all-one columns; `python src/x.py` import failure (docs now use `python -m`); Windows cp1252 stdout crash; CLAHE pickling with `num_workers > 0`; Grad-CAM layer lookup under transformers 5.x; 11 GB Docker image (75eeb12, 9dbbbc6).

## 2026-05-16
### Fixed
- Bug fixes and documentation corrections (1314afd).

## 2026-03-18
### Added
- Initial commit: ThoraVis chest X-ray classifier (242a426).
