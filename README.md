# Self-Supervised Dehoneycomb and Deblurring for Fiber Bundle Imaging

Uncalibrated fiber image recovery: **simultaneous deblurring + de‑honeycomb** from a single input, without external calibration targets.  
The core model uses a physical S/R forward model on the fiber lattice plus a DIP‑style image prior, optimized end‑to‑end.

## Goals
- Remove honeycomb artifacts from multi‑core fiber images.
- Recover a sharp, clean image (deblur) **without calibration**.
- Estimate lattice, core footprint, and blur jointly from the input.

## Repository Highlights
- `SR_model.py`: lattice detection, template `g` estimation, S/R model, diagnostics/visualizations.
- `SR_DIP_joint_V2.py`: joint **deblur + de‑honeycomb** reconstruction (core S/R + DIP).
- `selfdeblur_tyf_V7.py`: baseline DIP deblurring with physics‑guided kernel.
- `datasets/fibre/`: fiber inputs; `results/`: outputs and diagnostics.

## Setup
Python 3.8+ with PyTorch, OpenCV, NumPy, tqdm.
```bash
pip install torch torchvision opencv-python numpy tqdm pillow matplotlib scikit-image
```

## Quick Start
### 1) Lattice + template estimation (diagnostics)
Reads the same data format as SR_model:
```bash
python SR_model.py --data_path datasets/fibre/ --image 00000000_350000.bmp --outdir results/fibre_SRout
```
Outputs include:
- `points_overlay.png`, `points_canvas.png`: detected lattice points
- `g.png`: estimated single‑core footprint
- `c_obs_map.png`: per‑core sampling visualization

### 2) Joint reconstruction (deblur + de‑honeycomb)
```bash
python SR_DIP_joint_V2.py \
  --data_path datasets/fibre/ \
  --image 00000000_350000.bmp \
  --outdir results/fibre_joint \
  --kernel_size 31 31 \
  --num_iter 1500 \
  --save_frequency 100
```
Key outputs:
- `x_*.png`: reconstructed clean image
- `y_hat_*.png`: re‑rendered honeycomb image
- `k_*.png`: estimated blur kernel

## Model Summary
Forward model:
1. **Blur**: `b = k ⊗ x`
2. **Sampling**: per‑core scalar `c_m = <b, φ_m>` (local kernel around core)
3. **Rendering**: `ŷ(u) = Σ a_m g(u − p_m) c_m + o`
   - `p_m`: fixed lattice centers
   - `g`: core footprint (estimated once from the image)
   - `a_m`: optional per‑core gains (can be added with smoothing)
   - `o`: low‑frequency background term

Optimization is zero‑shot: DIP image prior + kernel parameters are optimized directly on the input.

## Notes
- Use `SR_model.py` to validate lattice detection and `g` quality before joint optimization.
- If `g.png` has bright borders, check `estimate_g_template` settings and patch scale.
- Large datasets/results are present in this repo; consider `.gitignore` if you want a lightweight fork.

## Citation / Reference
Paper title: **Self-Supervised Dehoneycomb and Deblurring for Fiber Bundle Imaging**.  
This codebase builds on the SelfDeblur (Deep Image Prior for blind deconvolution) idea and extends it with a fiber S/R forward model for uncalibrated recovery.
