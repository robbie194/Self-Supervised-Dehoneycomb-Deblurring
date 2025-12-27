# Repository Guidelines

## Project Structure & Module Organization
- `selfdeblur_tyf_V*.py`: zero‑shot blind deblurring variants (V3–V6) and baselines.
- `SR_model.py`: fiber honeycomb S/R pipeline with FFT‑based lattice detection and diagnostics.
- `networks/`: image generator and kernel nets; `loss/`: TV/SSIM and helpers.
- `utils/`: utilities (e.g., `utils/crop_image.py` for patch extraction).
- `datasets/`: input images; `results/`: saved outputs and debug artifacts.
- `evaluate_deblur/`: measurement and plotting utilities.

## Build, Test, and Development Commands
- Env: `python3 -m venv .venv && source .venv/bin/activate`
- Deps: `pip install torch torchvision opencv-python scikit-image pillow tqdm matplotlib`
- Run SelfDeblur (example):
  - `python selfdeblur_tyf_V3.py --data_path datasets/pumpkin --data_name ref.png --save_path results/pumpkin --kernel_size 31 31 --num_iter 4000`
- Run S/R fiber detection (FFT default):
  - `python SR_model.py --image Image_20251130043828722.bmp --outdir results/fibre_SRout`
  - Saves `fft_mag.png`, `points_overlay.png`, `points_canvas.png`, `sr_debug.txt`.
- Crop patches: `python utils/crop_image.py --image datasets/fibre/IMG.bmp --centers "120,80;300,200" --patch_size 41`

## Coding Style & Naming Conventions
- Python 3; 4‑space indent; limit lines ≈100 chars.
- snake_case for functions/modules; PascalCase for classes.
- Add short docstrings for new public APIs; avoid wildcard imports.
- Keep output naming consistent: `x_*.png`, `k_*.png`, `c_*.png`, diagnostic `*.npy/*.txt`.

## Testing Guidelines
- Prefer quick sanity runs on small crops; save intermediates every 50–100 iters.
- For S/R, visually check overlays and FFT peaks; NCC/MSE helpers exist in `SR_model.py`.
- If GT available, use `evaluate_deblur` to compute PSNR/SSIM.

## Commit & Pull Request Guidelines
- Use `<scope>: <imperative summary>` (e.g., `sr: add fft offset search`).
- PRs include: what/why, flags/params, sample outputs under `results/`, and runtime env.

## Debug & Logging
- Enable FFT mode in `SR_model.py` to save `fft_mag_peaks.png` and `core_points_xy.npy`.
- For difficult cases, rerun with `--detect_mode spatial` as fallback and compare overlays.

## Workflow
- After each successful run, execute: `git status`, then commit and push the current changes.
