# UniMAT Paper Code Package

This package contains the paper-aligned UniMAT implementation and ablation scripts collected from `unimat_paper`.

## What Is Included

- `unimat_paper/joint_detection_tracking_model.py`: core UniMAT modules, including TSA, CMA, MAA, AFN, motion decomposition, CA-Kalman, and motion prior regulation.
- `unimat_paper/joint_losses.py`: auxiliary losses used by the paper-aligned model.
- `unimat_paper/integrated_tracking_system.py`: integrated detector-tracker wrapper.
- `unimat_paper/ablation_mot20.py`: main MOT20 ablation script.
- `unimat_paper/ablation_omega_mot.py`: motion prior weight ablation.
- `unimat_paper/ablation_fps_lightweight.py`: lightweight/FPS ablation.
- `unimat_paper/ablation_loss_sensitivity.py`: auxiliary loss weight sensitivity analysis.
- `unimat_paper/cross_dataset_validation.py`: MOT17 and DanceTrack cross-dataset validation.
- `paper_results/metrics/`: copied metric tables and summary figures from existing experiment outputs.

Large generated outputs are intentionally excluded, including `__pycache__`, per-frame visualizations, videos, and full MOT prediction text folders. Datasets and model checkpoints are also not included.

## External Code Boundary

The new UniMAT code is under `unimat_paper`, but the detection backbone is loaded from the parent Deformable DETR/DETR project. The scripts expect to be run from a repository layout like:

```text
repo_root/
  main.py
  models/
  configs/
    r50_deformable_detr-checkpoint.pth
  unimat_paper/
    ablation_mot20.py
    integrated_tracking_system.py
    ...
```

If publishing this as an independent repository, include the upstream DETR/Deformable DETR code or add it as a submodule. At runtime, `main.py` and `models/` must be importable from the parent directory of `unimat_paper`.

## Installation

Python 3.10 is recommended.

```bash
pip install -r requirements.txt
```

For GPU experiments, install the PyTorch build that matches your CUDA version before or instead of the generic `torch` line in `requirements.txt`.

## Data And Checkpoints

Prepare datasets in MOT-style layout:

```text
MOT20/train/MOT20-01/img1/000001.jpg
MOT20/train/MOT20-01/gt/gt.txt
MOT17/train/MOT17-02-FRCNN/img1/000001.jpg
DanceTrack/train/dancetrack0001/img1/00000001.jpg
```

Prepare a Deformable DETR checkpoint, for example:

```text
configs/r50_deformable_detr-checkpoint.pth
```

You can also pass an absolute checkpoint path with `--model`.

## Run Examples

Main MOT20 ablation:

```bash
python unimat_paper/ablation_mot20.py \
  --mot20 /path/to/MOT20/train \
  --model configs/r50_deformable_detr-checkpoint.pth \
  --out outputs/mot20_ablation \
  --device cuda:0 \
  --conf 0.5
```

Motion prior ablation:

```bash
python unimat_paper/ablation_omega_mot.py \
  --mot20 /path/to/MOT20/train \
  --model configs/r50_deformable_detr-checkpoint.pth \
  --out outputs/omega_ablation \
  --device cuda:0
```

Lightweight/FPS ablation:

```bash
python unimat_paper/ablation_fps_lightweight.py \
  --mot20 /path/to/MOT20/train \
  --model configs/r50_deformable_detr-checkpoint.pth \
  --out outputs/fps_lightweight \
  --device cuda:0
```

Auxiliary loss sensitivity:

```bash
python unimat_paper/ablation_loss_sensitivity.py \
  --mot20 /path/to/MOT20/train \
  --model configs/r50_deformable_detr-checkpoint.pth \
  --out outputs/loss_sensitivity \
  --device cuda:0 \
  --epochs 3
```

MOT17 validation:

```bash
python unimat_paper/cross_dataset_validation.py \
  --mot17 /path/to/MOT17/train \
  --mot17-seq-suffix FRCNN \
  --model configs/r50_deformable_detr-checkpoint.pth \
  --out outputs/mot17_validation \
  --device cuda:0
```

DanceTrack validation:

```bash
python unimat_paper/cross_dataset_validation.py \
  --dancetrack /path/to/DanceTrack/train \
  --model configs/r50_deformable_detr-checkpoint.pth \
  --out outputs/dancetrack_validation \
  --device cuda:0
```

For a quick smoke test, add `--limit 10` to process only a small number of frames per sequence.

## Reproducibility Notes

- All scripts create their output directory automatically.
- `motmetrics` is used for IDF1/MOTA-style metrics.
- `trackeval` is used when available for HOTA/CLEAR/Identity metrics; the main script falls back to simpler evaluation when TrackEval import fails.
- Existing metric summaries were copied to `paper_results/metrics` for reference. They are not required for running the code.

