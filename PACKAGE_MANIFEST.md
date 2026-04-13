# Package Manifest

## Included Source Files

| Path | Purpose |
| --- | --- |
| `unimat_paper/joint_detection_tracking_model.py` | Core UniMAT model modules |
| `unimat_paper/joint_losses.py` | Auxiliary loss functions |
| `unimat_paper/integrated_tracking_system.py` | Integrated tracking system |
| `unimat_paper/ablation_mot20.py` | Main MOT20 ablation |
| `unimat_paper/ablation_omega_mot.py` | Motion prior weight ablation |
| `unimat_paper/ablation_fps_lightweight.py` | Lightweight/FPS ablation |
| `unimat_paper/ablation_loss_sensitivity.py` | Loss weight sensitivity analysis |
| `unimat_paper/cross_dataset_validation.py` | MOT17/DanceTrack validation |

## Excluded From This Package

- `__pycache__/` and `.pyc` files
- Raw MOT prediction folders
- Per-frame visualization folders
- Generated videos
- Datasets
- Model checkpoints
- Parent DETR/Deformable DETR source tree

The parent DETR/Deformable DETR source tree is an external runtime dependency because these scripts import `main.py` and `models/` from the repository root.

