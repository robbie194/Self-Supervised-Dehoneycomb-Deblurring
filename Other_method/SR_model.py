import argparse
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List
import json
import json

import numpy as np
import cv2

from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.signal import fftconvolve
import matplotlib.pyplot as plt


# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize float image to uint8 for saving."""
    x = img.astype(np.float32)
    x = x - np.min(x)
    mx = np.max(x)
    if mx < 1e-8:
        return np.zeros_like(x, dtype=np.uint8)
    x = x / mx
    return (255.0 * x).clip(0, 255).astype(np.uint8)


def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img.astype(np.float32)



def preprocess(img: np.ndarray) -> np.ndarray:
    """
    Mild preprocessing:
    - normalize to [0, 1]
    - optional CLAHE to enhance honeycomb contrast
    """
    x = img.copy().astype(np.float32)
    x = x - np.min(x)
    mx = np.max(x)
    if mx > 1e-8:
        x = x / mx

    # CLAHE helps when contrast varies (vignetting)
    x8 = (255.0 * x).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    x8 = clahe.apply(x8)
    x = x8.astype(np.float32) / 255.0
    return x


def dog_bandpass(x: np.ndarray, sigma1: float, sigma2: float) -> np.ndarray:
    """Difference-of-Gaussians bandpass."""
    g1 = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma1, sigmaY=sigma1)
    g2 = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma2, sigmaY=sigma2)
    return (g1 - g2).astype(np.float32)


def normalize01(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    a = a - a.min()
    m = a.max()
    if m > 1e-8:
        a = a / m
    return a


def normalized_cross_correlation(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Compute NCC between two same-shape images."""
    aa = a.astype(np.float32).ravel()
    bb = b.astype(np.float32).ravel()
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = (np.linalg.norm(aa) * np.linalg.norm(bb) + eps)
    return float(np.dot(aa, bb) / denom)


# -----------------------------
# Core detection
# -----------------------------

@dataclass
class CoreDetectionResult:
    points_xy: np.ndarray  # shape [M,2] in (x,y)
    pitch: float           # estimated nearest-neighbor distance in pixels
    response: np.ndarray   # bandpass response used for detection


def _peak_local_max_fallback(resp: np.ndarray,
                            min_distance: int,
                            threshold_abs: float,
                            exclude_border: int) -> np.ndarray:
    """
    Fallback peak detector if skimage is unavailable.
    Finds local maxima using maximum filter.
    Returns coordinates in (y,x) order.
    """
    # Maximum filter for local maxima
    footprint = ndimage.generate_binary_structure(2, 2)
    # Expand footprint to approximate min_distance
    size = 2 * min_distance + 1
    max_f = ndimage.maximum_filter(resp, size=size, mode='nearest')
    peaks = (resp == max_f) & (resp >= threshold_abs)

    # Exclude borders
    if exclude_border > 0:
        peaks[:exclude_border, :] = False
        peaks[-exclude_border:, :] = False
        peaks[:, :exclude_border] = False
        peaks[:, -exclude_border:] = False

    coords = np.column_stack(np.nonzero(peaks))  # (y,x)

    # If too many peaks, keep strongest ones (optional)
    if coords.shape[0] > 50000:
        vals = resp[coords[:, 0], coords[:, 1]]
        idx = np.argsort(vals)[-50000:]
        coords = coords[idx]
    return coords


def detect_core_centers(x: np.ndarray,
                        min_distance: Optional[int] = None,
                        threshold_quantile: float = 0.995,
                        exclude_border: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect core centers from a preprocessed image x in [0,1].
    Returns:
      - coords_yx: [M,2] (y,x)
      - resp: bandpass response used
    """
    # Bandpass tuned to honeycomb structure: these can be adjusted
    # sigma1 small ~ 1-2 px, sigma2 larger ~ 4-8 px
    resp = dog_bandpass(x, sigma1=1.2, sigma2=4.0)
    resp = resp - resp.min()
    if resp.max() > 1e-8:
        resp = resp / resp.max()

    thr = float(np.quantile(resp, threshold_quantile))

    # If min_distance is unknown, start with a permissive value
    if min_distance is None:
        min_distance = 6

    # Try skimage peak_local_max if available
    coords_yx = None
    try:
        from skimage.feature import peak_local_max  # type: ignore
        coords_yx = peak_local_max(
            resp,
            min_distance=min_distance,
            threshold_abs=thr,
            exclude_border=exclude_border,
            num_peaks=np.inf
        )
    except Exception:
        coords_yx = _peak_local_max_fallback(
            resp,
            min_distance=min_distance,
            threshold_abs=thr,
            exclude_border=exclude_border
        )

    return coords_yx.astype(np.int32), resp.astype(np.float32)


def _local_tophat(x: np.ndarray, radius: int) -> np.ndarray:
    """White top-hat to enhance bright blobs under uneven background."""
    r = max(1, int(radius))
    ksize = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    th = cv2.morphologyEx((x * 255.0).astype(np.uint8), cv2.MORPH_TOPHAT, kernel)
    return th.astype(np.float32) / 255.0


def _local_norm(x: np.ndarray, k: int = 31, eps: float = 1e-6) -> np.ndarray:
    """Local contrast normalization."""
    k = max(3, int(k) | 1)
    mean = cv2.blur(x, (k, k))
    mean2 = cv2.blur(x * x, (k, k))
    var = np.clip(mean2 - mean * mean, 0.0, None)
    std = np.sqrt(var + eps)
    return (x - mean) / (std + eps)


def _matched_filter_multiscale(x: np.ndarray, sigmas: List[float]) -> np.ndarray:
    """Max response of normalized Gaussian matched filters over multiple scales."""
    best = np.zeros_like(x, dtype=np.float32)
    for s in sigmas:
        s = float(max(0.6, min(8.0, s)))
        ksize = int(2 * np.ceil(3 * s) + 1)
        gk = cv2.getGaussianKernel(ksize, s)
        g2d = (gk @ gk.T).astype(np.float32)
        g2d /= (g2d.sum() + 1e-8)
        resp = cv2.filter2D(x, -1, g2d, borderType=cv2.BORDER_REPLICATE).astype(np.float32)
        best = np.maximum(best, resp)
    return best


def _ring_kernel(size: int, sigma_inner: float, sigma_outer: float) -> np.ndarray:
    """Difference-of-Gaussians kernel to emphasize donut/ring spots.
    Returns zero-mean, unit-sum-abs kernel for stability.
    """
    k = int(max(3, size | 1))
    gk1 = cv2.getGaussianKernel(k, max(0.6, float(sigma_inner)))
    gk2 = cv2.getGaussianKernel(k, max(0.8, float(sigma_outer)))
    g1 = (gk1 @ gk1.T).astype(np.float32)
    g2 = (gk2 @ gk2.T).astype(np.float32)
    ring = g2 - g1
    ring = ring - float(ring.mean())
    sabs = float(np.sum(np.abs(ring))) + 1e-8
    ring = ring / sabs
    return ring.astype(np.float32)


def subpixel_refine_from_score(score: np.ndarray, pts_yx: np.ndarray) -> np.ndarray:
    """Refine (y,x) using 3x3 score COM around integer peak; returns float coords."""
    H, W = score.shape
    out = []
    for (y, x) in pts_yx:
        xi = int(np.clip(x, 1, W - 2))
        yi = int(np.clip(y, 1, H - 2))
        win = score[yi - 1:yi + 2, xi - 1:xi + 2].astype(np.float32)
        yy, xx = np.mgrid[-1:2, -1:2].astype(np.float32)
        wsum = float(win.sum()) + 1e-8
        dx = float((win * xx).sum() / wsum)
        dy = float((win * yy).sum() / wsum)
        out.append([yi + dy, xi + dx])
    return np.array(out, dtype=np.float32)


def _orig_local_centroid(o: np.ndarray,
                         cx: float,
                         cy: float,
                         rs: int,
                         q: float = 0.85,
                         p: float = 2.0) -> Tuple[float, float, float]:
    """Subpixel center from original image using ring-aware, intensity-weighted centroid.
    - Uses an annular band around the local radial peak to better center donut-like cores.
    - Falls back to window-thresholded centroid or brightest pixel if the ring is not clear.
    Returns (x, y, val) in absolute image coords.
    """
    H, W = o.shape
    rs = int(max(2, rs))
    # Local window bounds
    x1 = max(0, int(np.floor(cx)) - rs)
    y1 = max(0, int(np.floor(cy)) - rs)
    x2 = min(W, int(np.floor(cx)) + rs + 1)
    y2 = min(H, int(np.floor(cy)) + rs + 1)
    tile = o[y1:y2, x1:x2]
    if tile.size == 0:
        return float(cx), float(cy), 0.0

    # Absolute coordinate grid for the tile
    xs_abs = np.arange(x1, x2, dtype=np.float32)
    ys_abs = np.arange(y1, y2, dtype=np.float32)
    XX, YY = np.meshgrid(xs_abs, ys_abs, indexing='xy')

    # Radial distances from the seed (cx, cy)
    DX = XX - float(cx)
    DY = YY - float(cy)
    RR = np.sqrt(DX * DX + DY * DY)

    # Estimate ring radius by radial profile of mean intensity within [0.2, 0.9] * rs
    rmin = 0.2 * rs
    rmax = 0.9 * rs
    nbins = max(16, int(np.ceil(rmax)))
    rb = np.clip(RR.astype(np.int32), 0, nbins - 1)
    prof = np.zeros((nbins,), dtype=np.float32)
    cnt = np.zeros((nbins,), dtype=np.int32)
    flat_tile = tile.astype(np.float32).ravel()
    flat_rb = rb.ravel()
    for k in range(flat_tile.size):
        b = flat_rb[k]
        prof[b] += flat_tile[k]
        cnt[b] += 1
    cnt = np.maximum(cnt, 1)
    prof = prof / cnt.astype(np.float32)
    lo = int(max(1, np.floor(rmin)))
    hi = int(min(nbins - 1, np.ceil(rmax)))
    if hi <= lo:
        lo = 1
        hi = nbins - 1
    seg = prof[lo:hi]
    r_peak = None
    if seg.size > 0:
        k = int(np.argmax(seg))
        r_peak = float(lo + k)

    # Build ring mask and compute weighted centroid in annulus
    ring_ok = False
    if r_peak is not None and np.isfinite(r_peak):
        ring_w = max(2.0, 0.15 * rs)
        mask = np.abs(RR - r_peak) <= ring_w
        if np.count_nonzero(mask) > 20:
            # Weights from top-quantile intensities within the ring
            ring_vals = tile[mask]
            t = float(np.quantile(ring_vals, q))
            Wmask = np.clip(ring_vals - t, 0.0, None)
            if p != 1.0:
                Wmask = np.power(Wmask, float(p))
            sw = float(Wmask.sum())
            if sw > 1e-8:
                # Centroid over ring only
                XXm = XX[mask].astype(np.float32)
                YYm = YY[mask].astype(np.float32)
                x = float((Wmask * XXm).sum() / sw)
                y = float((Wmask * YYm).sum() / sw)
                xi = int(np.clip(round(x), 0, W - 1))
                yi = int(np.clip(round(y), 0, H - 1))
                return x, y, float(o[yi, xi])
            ring_ok = False

    # Fallback 1: window-based threshold centroid (blob-like)
    t = float(np.quantile(tile, q))
    w = np.clip(tile - t, 0.0, None)
    if p != 1.0:
        w = np.power(w, float(p))
    sw = float(w.sum())
    if sw > 1e-8:
        x = float((w * XX).sum() / sw)
        y = float((w * YY).sum() / sw)
        xi = int(np.clip(round(x), 0, W - 1))
        yi = int(np.clip(round(y), 0, H - 1))
        return x, y, float(o[yi, xi])

    # Fallback 2: brightest pixel
    j = int(np.argmax(tile))
    py = j // (x2 - x1)
    px = j % (x2 - x1)
    x = float(x1 + px)
    y = float(y1 + py)
    return x, y, float(tile[py, px])


def guided_refine_points(score: np.ndarray,
                         pts_lattice_xy: np.ndarray,
                         search_radius: float,
                         exclude_border: int = 2,
                         orig: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each FFT-predicted lattice point, find the best local maximum within a
    small window around it on the score map. Returns (refined_points_xy, peak_vals).
    Guarantees one output per lattice site to preserve coverage.
    """
    H, W = score.shape
    r = int(max(1, round(search_radius)))

    # 1) Lattice-guided local snapping
    out_xy = np.zeros_like(pts_lattice_xy, dtype=np.float32)
    vals = np.zeros((pts_lattice_xy.shape[0],), dtype=np.float32)
    for i, (x0, y0) in enumerate(pts_lattice_xy):
        xi = int(round(x0))
        yi = int(round(y0))
        x1 = max(exclude_border, xi - r)
        y1 = max(exclude_border, yi - r)
        x2 = min(W - 1 - exclude_border, xi + r + 1)
        y2 = min(H - 1 - exclude_border, yi + r + 1)
        if x1 >= x2 or y1 >= y2:
            out_xy[i] = [x0, y0]
            vals[i] = 0.0
            continue
        tile = score[y1:y2, x1:x2]
        j = int(np.argmax(tile))
        ty = y1 + j // (x2 - x1)
        tx = x1 + j % (x2 - x1)
        # subpixel refine using 3x3 COM around (ty,tx)
        tyc = int(np.clip(ty, 1, H - 2))
        txc = int(np.clip(tx, 1, W - 2))
        sub = subpixel_refine_from_score(score, np.array([[tyc, txc]], dtype=np.int32))
        ry = float(sub[0, 0])
        rx = float(sub[0, 1])
        out_xy[i] = [rx, ry]
        vals[i] = float(score[int(round(ry)), int(round(rx))])

    # 2) Score-driven additions to rescue strong peaks far from any lattice site
    try:
        from scipy.spatial import cKDTree  # already imported at module level; safe if present
        import numpy as _np  # alias to avoid shadowing
        # Threshold by high quantile to select only obvious bright peaks
        add_quantile = 0.9975
        thr = float(np.quantile(score, add_quantile))
        # NMS window tied to search radius; separation from existing slightly smaller than search radius
        nms_min_dist = max(2, int(round(0.6 * r)))
        sep_dist = float(max(2, int(round(0.9 * r))))
        coords = _nms_from_score(score, min_distance=nms_min_dist, threshold_abs=thr, exclude_border=max(4, exclude_border))
        if coords.size > 0:
            cand_xy = np.stack([coords[:, 1], coords[:, 0]], axis=1).astype(np.float32)
            # Filter out candidates too close to existing refined points
            if out_xy.shape[0] > 0:
                tree = cKDTree(out_xy)
                d, _ = tree.query(cand_xy, k=1)
                keep = d >= sep_dist
                cand_xy = cand_xy[keep]
            # Cap additions to a fraction of lattice points to avoid overgrowth
            max_add = max(100, int(0.12 * max(1, pts_lattice_xy.shape[0])))
            if cand_xy.shape[0] > 0:
                # Sort by score value (desc)
                vals_c = np.array([float(score[int(round(y)), int(round(x))]) for (x, y) in cand_xy], dtype=np.float32)
                order = np.argsort(vals_c)[::-1]
                cand_xy = cand_xy[order][:max_add]
                vals_c = vals_c[order][:max_add]
                # Merge
                out_xy = np.concatenate([out_xy, cand_xy], axis=0)
                vals = np.concatenate([vals, vals_c], axis=0)
    except Exception:
        # If anything goes wrong, keep the lattice-guided result
        pass

    # 3) Original-image-driven bright peak additions (optional)
    # orig = None
    if orig is not None:
        try:
            from scipy.spatial import cKDTree  # global import already present
            o = orig.astype(np.float32)
            o = o - o.min()
            om = o.max()
            if om > 1e-8:
                o = o / om
            # Locate large uncovered areas via distance transform on current points
            H, W = o.shape
            occ = np.ones((H, W), dtype=np.uint8) * 255
            if out_xy.shape[0] > 0:
                xs = np.clip(np.round(out_xy[:, 0]).astype(np.int32), 0, W - 1)
                ys = np.clip(np.round(out_xy[:, 1]).astype(np.int32), 0, H - 1)
                occ[ys, xs] = 0
            dt = cv2.distanceTransform(occ, cv2.DIST_L2, 3).astype(np.float32)

            # Take dt peaks above a threshold as void centers
            void_thr = float(max(0, 1.5 * r))
            nms_void = max(0, int(round(1 * r)))
            coords_void = _nms_from_score(dt, min_distance=nms_void, threshold_abs=void_thr, exclude_border=max(4, exclude_border))

            if coords_void.size > 0:
                void_vals = dt[coords_void[:, 0], coords_void[:, 1]].astype(np.float32)
                order_v = np.argsort(void_vals)[::-1]
                coords_void = coords_void[order_v]

                # Original-intensity threshold to ensure truly bright cores
                bright_thr = float(np.quantile(o, 0.5))
                sep_dist = float(max(2, int(round(1 * r))))
                max_add2 = max(50, int(0.10 * max(1, pts_lattice_xy.shape[0])))
                add_list, add_vals = [], []
                tree_cur = cKDTree(out_xy) if out_xy.shape[0] > 0 else None
                for (vy, vx) in coords_void:
                    if len(add_list) >= max_add2:
                        break
                    rs = max(2, int(round(0.6 * r)))
                    # subpixel centroid from original image within window
                    tx, ty, val = _orig_local_centroid(o, float(vx), float(vy), rs=rs*2, q=0.5, p=2.5)
                    if val < bright_thr:
                        continue
                    # separation to current and new additions
                    if tree_cur is not None:
                        d, _ = tree_cur.query([[tx, ty]], k=1)
                        if float(d[0]) < sep_dist:
                            continue
                    if add_list:
                        from scipy.spatial import cKDTree as _Tree
                        tree_add = _Tree(np.array(add_list, dtype=np.float32))
                        d2, _ = tree_add.query([[tx, ty]], k=1)
                        if float(d2[0]) < sep_dist:
                            continue
                    add_list.append([float(tx), float(ty)])
                    add_vals.append(val)

                if add_list:
                    cand2 = np.array(add_list, dtype=np.float32)
                    vals2 = np.array(add_vals, dtype=np.float32)
                    out_xy = np.concatenate([out_xy, cand2], axis=0)
                    vals = np.concatenate([vals, vals2], axis=0)
        except Exception:
            pass

    # 4) Lattice backfill for large voids (very dark regions not resolved by score/orig)
    # try:
    #     from scipy.spatial import cKDTree  # ensure available
    #     if pts_lattice_xy.shape[0] > 0:
    #         backfill_dist = max(2.0, 1.5 * float(r))  # ~0.55*pitch if r≈0.5*pitch
    #         if out_xy.shape[0] > 0:
    #             tree_sel = cKDTree(out_xy)
    #             d_to_sel, _ = tree_sel.query(pts_lattice_xy, k=1)
    #         else:
    #             d_to_sel = np.full((pts_lattice_xy.shape[0],), np.inf, dtype=np.float32)
    #         miss_mask = d_to_sel > backfill_dist
    #         if np.any(miss_mask):
    #             pts_missing = pts_lattice_xy[miss_mask]
    #             # Limit additions to avoid overgrowth: keep farthest first
    #             order = np.argsort(d_to_sel[miss_mask])[::-1]
    #             pts_missing = pts_missing[order]
    #             max_backfill = max(50, int(0.08 * max(1, pts_lattice_xy.shape[0])))
    #             pts_missing = pts_missing[:max_backfill]
    #             if pts_missing.shape[0] > 0:
    #                 # Assign values from original if available, else from score (for bookkeeping only)
    #                 Hs, Ws = score.shape
    #                 if orig is not None:
    #                     Ho, Wo = orig.shape
    #                     xi = np.clip(np.round(pts_missing[:, 0]).astype(np.int32), 0, Wo - 1)
    #                     yi = np.clip(np.round(pts_missing[:, 1]).astype(np.int32), 0, Ho - 1)
    #                     vals_m = (orig[yi, xi]).astype(np.float32)
    #                 else:
    #                     xi = np.clip(np.round(pts_missing[:, 0]).astype(np.int32), 0, Ws - 1)
    #                     yi = np.clip(np.round(pts_missing[:, 1]).astype(np.int32), 0, Hs - 1)
    #                     vals_m = (score[yi, xi]).astype(np.float32)
    #                 out_xy = np.concatenate([out_xy, pts_missing.astype(np.float32)], axis=0)
    #                 vals = np.concatenate([vals, vals_m], axis=0)
    # except Exception:
    #     pass

    return out_xy.astype(np.float32), vals.astype(np.float32)


def deduplicate_close_points(points_xy: np.ndarray,
                             values: np.ndarray,
                             min_sep: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Greedy non-maximum suppression over points to avoid dense clusters.
    Keeps highest-valued point within min_sep radius and removes others.
    Returns (points_kept, values_kept, keep_indices).
    """
    if points_xy.size == 0:
        return points_xy, values, np.arange(0)
    N = points_xy.shape[0]
    order = np.argsort(values)[::-1]
    active = np.ones(N, dtype=bool)
    tree = cKDTree(points_xy)
    keep_idx = []
    r = float(min_sep)
    for i in order:
        if not active[i]:
            continue
        keep_idx.append(i)
        nbrs = tree.query_ball_point(points_xy[i], r)
        active[nbrs] = False
        active[i] = True  # ensure the kept one stays active logically
    keep_idx = np.array(keep_idx, dtype=np.int32)
    return points_xy[keep_idx], values[keep_idx], keep_idx


def _nms_from_score(score: np.ndarray, min_distance: int, threshold_abs: float, exclude_border: int = 10) -> np.ndarray:
    """Local maxima using maximum filter on a score map; returns (y,x)."""
    size = max(1, int(min_distance) * 2 + 1)
    max_f = ndimage.maximum_filter(score, size=size, mode='nearest')
    peaks = (score == max_f) & (score >= threshold_abs)
    if exclude_border > 0:
        peaks[:exclude_border, :] = False
        peaks[-exclude_border:, :] = False
        peaks[:, :exclude_border] = False
        peaks[:, -exclude_border:] = False
    coords = np.column_stack(np.nonzero(peaks))
    return coords.astype(np.int32)


def detect_core_centers_spatial_advanced(x: np.ndarray,
                                         hint_pitch: Optional[float] = None,
                                         debug_outdir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Advanced spatial detection:
      - bandpass (DoG) + top-hat enhancement
      - multi-scale Gaussian matched filter + local normalization
      - peak NMS with adaptive threshold
      - tile-wise completion using pitch prior
      - subpixel refinement
    Returns (points_xy [M,2], resp_vis, score_vis, pitch_est)
    """
    H, W = x.shape
    # 1) Enhance
    resp_dog = dog_bandpass(x, sigma1=1.2, sigma2=4.0)
    resp_dog = np.clip(resp_dog, 0.0, None)
    th = _local_tophat(x, radius=7 if hint_pitch is None else max(3, int(0.2 * hint_pitch)))
    enh = normalize01(0.7 * resp_dog + 0.3 * th)

    # 2) Multi-scale matched filtering
    if hint_pitch is not None and hint_pitch > 0:
        rad = max(2.0, float(0.25 * hint_pitch))
        sigmas = [0.6 * rad, 0.85 * rad, 1.1 * rad]
    else:
        sigmas = [1.0, 1.5, 2.0, 2.5]
    score = _matched_filter_multiscale(enh, sigmas)
    score = _local_norm(score, k=31)
    score = normalize01(np.clip(score, 0.0, None))

    # 3) Coarse peaks
    thr = float(np.quantile(score, 0.997))
    min_dist0 = 6 if hint_pitch is None else max(4, int(0.5 * hint_pitch))
    coords0 = _nms_from_score(score, min_distance=min_dist0, threshold_abs=thr, exclude_border=12)
    pts0_xy = np.stack([coords0[:, 1], coords0[:, 0]], axis=1).astype(np.float32) if coords0.size else np.zeros((0, 2), np.float32)

    # 4) Estimate pitch from coarse peaks if unknown
    if hint_pitch is None:
        pitch_est = None
        if pts0_xy.shape[0] >= 20:
            try:
                pitch_est = estimate_pitch_from_points(pts0_xy)
            except Exception:
                pitch_est = None
        if pitch_est is None:
            pitch_est = 10.0  # conservative default
    else:
        pitch_est = float(hint_pitch)

    # 5) Refined peaks with pitch-based NMS
    min_dist1 = max(4, int(0.6 * pitch_est))
    thr1 = float(np.quantile(score, 0.995))
    coords1 = _nms_from_score(score, min_distance=min_dist1, threshold_abs=thr1, exclude_border=12)
    pts1_yx = coords1 if coords1.size else np.zeros((0, 2), np.int32)
    # Subpixel refine
    pts1_yx_sub = subpixel_refine_from_score(score, pts1_yx) if pts1_yx.size else np.zeros((0, 2), np.float32)
    pts1_xy = np.stack([pts1_yx_sub[:, 1], pts1_yx_sub[:, 0]], axis=1) if pts1_yx_sub.size else np.zeros((0, 2), np.float32)

    # 6) Tile-wise completion to avoid missing regions
    cell = max(6, int(0.9 * pitch_est))
    existing = pts1_xy.tolist()
    taken = np.zeros((H, W), dtype=np.uint8)
    xi = np.clip(np.round(pts1_xy[:, 0]).astype(np.int32), 0, W - 1) if pts1_xy.size else np.array([], dtype=np.int32)
    yi = np.clip(np.round(pts1_xy[:, 1]).astype(np.int32), 0, H - 1) if pts1_xy.size else np.array([], dtype=np.int32)
    if pts1_xy.size:
        taken[yi, xi] = 1
    for y0 in range(0, H, cell):
        for x0 in range(0, W, cell):
            y1 = min(H, y0 + cell)
            x1 = min(W, x0 + cell)
            tile = score[y0:y1, x0:x1]
            if tile.size == 0:
                continue
            # pick top in tile if not already nearby
            max_val = float(tile.max())
            if max_val < thr1:
                continue
            idx = np.argmax(tile)
            ty = int(idx // (x1 - x0)) + y0
            tx = int(idx % (x1 - x0)) + x0
            # skip if close to existing peak
            if pts1_xy.size:
                d2 = (pts1_xy[:, 0] - tx) ** 2 + (pts1_xy[:, 1] - ty) ** 2
                if (d2 < (0.4 * pitch_est) ** 2).any():
                    continue
            # add candidate
            existing.append([float(tx), float(ty)])

    pts_xy_all = np.array(existing, dtype=np.float32) if len(existing) else pts1_xy

    # 7) Deduplicate by clustering within 0.5*pitch
    if pts_xy_all.shape[0] > 0:
        tree = cKDTree(pts_xy_all)
        clusters = tree.query_ball_tree(tree, r=0.5 * pitch_est)
        visited = np.zeros(pts_xy_all.shape[0], dtype=bool)
        keep = []
        for i, nbrs in enumerate(clusters):
            if visited[i]:
                continue
            cand = nbrs
            visited[cand] = True
            # choose point with highest score
            vals = [score[int(round(pts_xy_all[j, 1])), int(round(pts_xy_all[j, 0]))] for j in cand]
            jbest = cand[int(np.argmax(vals))]
            keep.append(jbest)
        pts_final = pts_xy_all[np.array(keep, dtype=np.int32)]
    else:
        pts_final = pts_xy_all

    # 8) Optional final subpixel refine
    if pts_final.shape[0] > 0:
        coords_yx_int = np.stack([np.clip(np.round(pts_final[:, 1]).astype(np.int32), 1, H - 2),
                                  np.clip(np.round(pts_final[:, 0]).astype(np.int32), 1, W - 2)], axis=1)
        pts_yx_ref = subpixel_refine_from_score(score, coords_yx_int)
        pts_final = np.stack([pts_yx_ref[:, 1], pts_yx_ref[:, 0]], axis=1)

    resp_vis = normalize01(enh)
    score_vis = normalize01(score)

    # Debug saves
    if debug_outdir:
        cv2.imwrite(os.path.join(debug_outdir, "spatial_response.png"), to_uint8(resp_vis))
        cv2.imwrite(os.path.join(debug_outdir, "spatial_score.png"), to_uint8(score_vis))
        overlay = _draw_points((x * 255).astype(np.uint8), pts_final, color=(0, 0, 255), r=3)
        cv2.imwrite(os.path.join(debug_outdir, "spatial_candidates_overlay.png"), overlay)

    return pts_final.astype(np.float32), resp_vis.astype(np.float32), score_vis.astype(np.float32), float(pitch_est)


def select_strong_score_peaks(score: np.ndarray,
                              existing_xy: np.ndarray,
                              pitch: float,
                              quantile: float = 0.9975,
                              sep_frac: float = 0.45,
                              max_frac: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """
    From the score map, select strong global peaks not already covered by existing points.
    - quantile: score threshold as upper quantile
    - sep_frac: minimum distance to existing points (as a fraction of pitch)
    - max_frac: cap on number of additions relative to |existing|
    Returns (new_pts_xy, new_vals).
    """
    H, W = score.shape
    thr = float(np.quantile(score, quantile))
    min_dist = max(2, int(round(sep_frac * float(pitch))))
    coords = _nms_from_score(score, min_distance=min_dist, threshold_abs=thr, exclude_border=12)
    if coords.size == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    cand_xy = np.stack([coords[:, 1], coords[:, 0]], axis=1).astype(np.float32)
    # filter by distance to existing
    if existing_xy is not None and existing_xy.shape[0] > 0:
        tree = cKDTree(existing_xy)
        d, _ = tree.query(cand_xy, k=1)
        keep = d >= float(min_dist)
        cand_xy = cand_xy[keep]
        if cand_xy.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    # sort by score value and cap
    vals = np.array([float(score[int(round(y)), int(round(x))]) for (x, y) in cand_xy], dtype=np.float32)
    order = np.argsort(vals)[::-1]
    cand_xy = cand_xy[order]
    vals = vals[order]
    max_add = int(max_frac * (existing_xy.shape[0] if existing_xy is not None else 0))
    if max_add <= 0:
        max_add = min(5000, cand_xy.shape[0])  # safety cap
    cand_xy = cand_xy[:max_add]
    vals = vals[:max_add]
    return cand_xy, vals


def estimate_pitch_from_points(points_xy: np.ndarray, k: int = 2) -> float:
    """
    Estimate honeycomb pitch as median nearest neighbor distance.
    points_xy: [M,2] (x,y)
    """
    if points_xy.shape[0] < 10:
        raise ValueError("Too few points to estimate pitch.")
    tree = cKDTree(points_xy)
    dists, _ = tree.query(points_xy, k=k)  # dists[:,0]=0, dists[:,1]=nearest
    nn = dists[:, 1]
    nn = nn[np.isfinite(nn)]
    if nn.size < 10:
        raise ValueError("Pitch estimation failed: insufficient finite distances.")
    return float(np.median(nn))


def refine_core_centers(x: np.ndarray,
                        initial_coords_yx: np.ndarray,
                        pitch: float,
                        exclude_border: int = 10) -> np.ndarray:
    """
    Re-run peak detection using estimated pitch as min_distance.
    """
    min_dist = max(3, int(round(0.65 * pitch)))
    coords_yx, _ = detect_core_centers(
        x,
        min_distance=min_dist,
        threshold_quantile=0.995,
        exclude_border=exclude_border
    )
    return coords_yx


def run_core_detection(img_gray: np.ndarray) -> CoreDetectionResult:
    x = preprocess(img_gray)

    coords_yx0, resp = detect_core_centers(x, min_distance=None, threshold_quantile=0.995, exclude_border=12)
    pts_xy0 = np.stack([coords_yx0[:, 1], coords_yx0[:, 0]], axis=1).astype(np.float32)

    pitch0 = estimate_pitch_from_points(pts_xy0)

    coords_yx = refine_core_centers(x, coords_yx0, pitch0, exclude_border=12)
    pts_xy = np.stack([coords_yx[:, 1], coords_yx[:, 0]], axis=1).astype(np.float32)

    pitch = estimate_pitch_from_points(pts_xy)

    return CoreDetectionResult(points_xy=pts_xy, pitch=pitch, response=resp)


# -----------------------------
# Template g estimation
# -----------------------------

@dataclass
class TemplateResult:
    g: np.ndarray           # [P,P] float32, sum=1
    patch_size: int
    radius: float
    n_patches: int


def extract_patch(img: np.ndarray, cx: float, cy: float, patch_size: int) -> Optional[np.ndarray]:
    """
    Subpixel patch extraction using cv2.getRectSubPix.
    Returns patch [P,P] or None if out of bounds.
    """
    P = patch_size
    h, w = img.shape
    # getRectSubPix expects (width,height) and center (x,y)
    if cx < 0 or cy < 0 or cx >= w or cy >= h:
        return None
    patch = cv2.getRectSubPix(img.astype(np.float32), (P, P), (float(cx), float(cy)))
    if patch is None or patch.shape != (P, P):
        return None
    return patch


def radial_symmetrize(g2d: np.ndarray) -> np.ndarray:
    """
    Enforce radial symmetry by averaging pixels with same radius.
    """
    P = g2d.shape[0]
    cy = (P - 1) / 2.0
    cx = (P - 1) / 2.0
    yy, xx = np.mgrid[0:P, 0:P]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    rmax = rr.max()
    nbins = int(np.ceil(rmax)) + 1
    rbin = np.clip(rr.astype(np.int32), 0, nbins - 1)

    out = np.zeros_like(g2d, dtype=np.float32)
    for b in range(nbins):
        mask = (rbin == b)
        if np.any(mask):
            out[mask] = float(np.mean(g2d[mask]))

    return out


def estimate_g_template(img_gray: np.ndarray,
                        points_xy: np.ndarray,
                        pitch: float,
                        patch_scale: float = 0.7,
                        use_median: bool = True,
                        enforce_radial: bool = True,
                        max_patches: int = 6000) -> TemplateResult:
    """
    Estimate single-core spot template g from many patches.
    - patch_size determined from pitch
    - each patch normalized to remove per-core gain
    """
    x = preprocess(img_gray)

    def _subpixel_center_align(patch: np.ndarray) -> np.ndarray:
        """Align patch by centering intensity-weighted centroid of bright region."""
        P = patch.shape[0]
        c = (P - 1) / 2.0
        # robust bright mask
        t = float(np.quantile(patch, 0.85))
        w = np.clip(patch - t, 0.0, None).astype(np.float32)
        if float(w.sum()) <= 1e-8:
            return patch
        yy, xx = np.mgrid[0:P, 0:P].astype(np.float32)
        sy = float((w * yy).sum() / (w.sum() + 1e-8))
        sx = float((w * xx).sum() / (w.sum() + 1e-8))
        dy = c - sy
        dx = c - sx
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        return cv2.warpAffine(patch.astype(np.float32), M, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    def _radial_taper(P: int, keep_frac: float = 0.8) -> np.ndarray:
        """Cosine taper: 1 in [0, r_keep], smoothly decays to 0 at border."""
        r_max = (P - 1) / 2.0
        r_keep = float(keep_frac * r_max)
        yy, xx = np.mgrid[0:P, 0:P]
        rr = np.sqrt((yy - r_max) ** 2 + (xx - r_max) ** 2)
        mask = np.ones((P, P), dtype=np.float32)
        ring = (rr > r_keep) & (rr <= r_max)
        t = np.zeros_like(rr, dtype=np.float32)
        t[ring] = (rr[ring] - r_keep) / max(1e-6, (r_max - r_keep))
        mask[ring] = 0.5 * (1.0 + np.cos(np.pi * t[ring]))
        mask[rr > r_max] = 0.0
        return mask.astype(np.float32)

    d = float(pitch)
    r = float(np.clip(patch_scale * d, 6.0, 60.0))
    P = int(2 * int(np.ceil(r)) + 1)
    P = max(P, 9)
    if P % 2 == 0:
        P += 1

    # Sample subset of points for speed
    M = points_xy.shape[0]
    idx = np.arange(M)
    if M > max_patches:
        np.random.seed(0)
        idx = np.random.choice(M, size=max_patches, replace=False)

    patches = []
    for i in idx:
        cx, cy = float(points_xy[i, 0]), float(points_xy[i, 1])
        patch = extract_patch(x, cx, cy, P)
        if patch is None:
            continue

        # Robust baseline removal: subtract low percentile + clamp
        base = float(np.percentile(patch, 10))
        patch = np.clip(patch - base, 0.0, None).astype(np.float32)

        # Subpixel alignment to center bright mass
        patch = _subpixel_center_align(patch)

        # Edge taper to suppress border energy
        taper = _radial_taper(P, keep_frac=0.8)
        patch = patch * taper

        s = float(patch.sum())
        if s < 1e-6:
            continue
        patch = patch / s

        patches.append(patch.astype(np.float32))

    if len(patches) < 50:
        raise RuntimeError("Too few valid patches to estimate g. Try lowering threshold or border exclusion.")

    stack = np.stack(patches, axis=0)  # [N,P,P]
    if use_median:
        g = np.median(stack, axis=0).astype(np.float32)
    else:
        g = np.mean(stack, axis=0).astype(np.float32)

    # Optional radial symmetry + enforce monotonic radial decay
    if enforce_radial:
        g = radial_symmetrize(g)
        # enforce non-increasing radial profile
        P = g.shape[0]
        cy = (P - 1) / 2.0
        cx = (P - 1) / 2.0
        yy, xx = np.mgrid[0:P, 0:P]
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        rmax = rr.max()
        nb = int(np.ceil(rmax)) + 1
        rbin = np.clip(rr.astype(np.int32), 0, nb - 1)
        prof = np.zeros((nb,), dtype=np.float32)
        cnt = np.zeros((nb,), dtype=np.int32)
        for b in range(nb):
            mask = (rbin == b)
            if np.any(mask):
                prof[b] = float(np.mean(g[mask]))
                cnt[b] = int(np.count_nonzero(mask))
        # monotonic non-increasing from center outward
        for b in range(1, nb):
            if prof[b] > prof[b - 1]:
                prof[b] = prof[b - 1]
        # rebuild g from prof
        g2 = np.zeros_like(g, dtype=np.float32)
        for b in range(nb):
            g2[rbin == b] = prof[b]
        g = g2

    # Normalize
    g = np.clip(g, 0.0, None)
    # extra edge taper to drive borders near 0
    g *= _radial_taper(g.shape[0], keep_frac=0.9)
    sm = float(g.sum())
    if sm < 1e-8:
        raise RuntimeError("Estimated g is near-zero; check patch extraction/normalization.")
    g = (g / sm).astype(np.float32)

    return TemplateResult(g=g, patch_size=P, radius=r, n_patches=len(patches))


# -----------------------------
# S and R
# -----------------------------

def _gaussian_kernel(P: int, sigma: float) -> np.ndarray:
    """Create normalized 2D Gaussian window of size P with std sigma (pixels)."""
    ax = np.arange(P, dtype=np.float32) - (P - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax, indexing='xy')
    k = np.exp(-(xx**2 + yy**2) / (2.0 * (sigma**2) + 1e-12)).astype(np.float32)
    s = float(k.sum())
    return (k / (s + 1e-12)).astype(np.float32)


def sampling_S(img: np.ndarray,
               points_xy: np.ndarray,
               g: np.ndarray,
               phi_sigma_frac: float = 0.25) -> np.ndarray:
    """
    Sampling S(b): local weighted average around each core center using a small Gaussian window phi.
    - img: [H,W] in [0,1]
    - points_xy: [M,2] (x,y)
    - g: [P,P] template (only used to pick patch size P)
    - phi_sigma_frac: phi sigma as a fraction of template radius (P/2)
    Returns c: [M]
    """
    P = int(g.shape[0])
    # choose phi sigma smaller than template radius
    rad = (P - 1) / 2.0
    phi_sigma = max(1.0, float(phi_sigma_frac * rad))
    phi = _gaussian_kernel(P, phi_sigma)  # normalized

    img_f = img.astype(np.float32)
    c = np.zeros((points_xy.shape[0],), dtype=np.float32)

    for i, (cx, cy) in enumerate(points_xy):
        patch = extract_patch(img_f, float(cx), float(cy), P)
        if patch is None:
            c[i] = 0.0
            continue
        # local background removal and clamp
        base = np.percentile(patch, 10)
        patch = np.clip(patch - base, 0.0, None)
        c[i] = float(np.sum(patch * phi))  # phi sums to 1

    return c.astype(np.float32)


def rendering_R(points_xy: np.ndarray,
                c: np.ndarray,
                g: np.ndarray,
                shape_hw: Tuple[int, int],
                a: Optional[np.ndarray] = None,
                bias: float = 0.0) -> np.ndarray:
    """
    Rendering R(c): splat amplitudes at core centers with spot g and optional per-core gains a.
      y_hat(u) = sum_m a_m * c_m * g(u - p_m) + bias
    """
    H, W = shape_hw
    imp = np.zeros((H, W), dtype=np.float32)
    amp = c.astype(np.float32).copy()
    if a is not None:
        amp = amp * a.astype(np.float32)

    # scatter to nearest pixel
    xs = np.clip(np.round(points_xy[:, 0]).astype(np.int32), 0, W - 1)
    ys = np.clip(np.round(points_xy[:, 1]).astype(np.int32), 0, H - 1)
    np.add.at(imp, (ys, xs), amp)

    y_hat = fftconvolve(imp, g.astype(np.float32), mode="same").astype(np.float32)
    if abs(bias) > 0:
        y_hat = y_hat + float(bias)
    return y_hat


def estimate_per_core_gain(y: np.ndarray,
                           y0_hat: np.ndarray,
                           points_xy: np.ndarray,
                           g: np.ndarray,
                           phi_sigma_frac: float = 0.25,
                           clamp: Tuple[float, float] = (0.2, 5.0)) -> np.ndarray:
    """
    Estimate per-core gains a_m from local ratio maps r(u)=y/(y0_hat+eps), averaged with a small Gaussian around p_m.
    """
    P = int(g.shape[0])
    rad = (P - 1) / 2.0
    phi_sigma = max(1.0, float(phi_sigma_frac * rad))
    phi = _gaussian_kernel(P, phi_sigma)
    eps = 1e-6
    rmap = y.astype(np.float32) / (y0_hat.astype(np.float32) + eps)

    a = np.ones((points_xy.shape[0],), dtype=np.float32)
    for i, (cx, cy) in enumerate(points_xy):
        num = extract_patch(rmap, float(cx), float(cy), P)
        if num is None:
            a[i] = 1.0
            continue
        ai = float(np.sum(num * phi))
        ai = float(np.clip(ai, clamp[0], clamp[1]))
        a[i] = ai
    return a


def smooth_gains(a: np.ndarray,
                 points_xy: np.ndarray,
                 pitch: float,
                 k: int = 6,
                 sigma_dist: Optional[float] = None) -> np.ndarray:
    """KNN smoothing of per-core gains on the lattice."""
    if sigma_dist is None:
        sigma_dist = float(pitch) * 0.5
    tree = cKDTree(points_xy)
    dists, idxs = tree.query(points_xy, k=min(k, points_xy.shape[0]))
    out = np.zeros_like(a, dtype=np.float32)
    for i in range(points_xy.shape[0]):
        di = dists[i]
        ii = idxs[i]
        w = np.exp(- (di ** 2) / (2.0 * (sigma_dist ** 2) + 1e-12)).astype(np.float32)
        w[0] = 1.0  # self
        sw = float(w.sum()) + 1e-12
        out[i] = float(np.dot(w, a[ii]) / sw)
    return out


# -----------------------------
# Lattice visualization from points + pitch
# -----------------------------

def _draw_points(img_gray: np.ndarray,
                 points_xy: np.ndarray,
                 color: Tuple[int, int, int] = (0, 0, 255),
                 r: int = 1) -> np.ndarray:
    out = cv2.cvtColor(to_uint8(img_gray), cv2.COLOR_GRAY2BGR)
    for (x, y) in points_xy:
        cv2.circle(out, (int(round(x)), int(round(y))), max(1, r), color, -1)
    return out

def draw_points_on_blank(shape_hw: Tuple[int, int],
                         points_xy: np.ndarray,
                         radius: int = 4,
                         bg_value: int = 255,
                         color: Tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
    """Draw detected points on a blank canvas for clear inspection. Returns BGR image."""
    H, W = shape_hw
    canvas = np.full((H, W, 3), fill_value=int(bg_value), dtype=np.uint8)
    for (x, y) in points_xy:
        cv2.circle(canvas, (int(round(x)), int(round(y))), max(1, radius), color, -1)
    return canvas


def build_lattice_edge_image(points_xy: np.ndarray,
                             pitch: float,
                             shape_hw: Tuple[int, int],
                             lo: float = 0.8,
                             hi: float = 1.2,
                             thickness: int = 1) -> np.ndarray:
    """Draw lines between pairs of points with distance within [lo,hi]*pitch."""
    H, W = shape_hw
    canvas = np.zeros((H, W), dtype=np.uint8)
    if points_xy.shape[0] == 0 or pitch <= 0:
        return canvas

    tree = cKDTree(points_xy)
    nbrs = tree.query_ball_point(points_xy, r=float(hi * pitch))
    lo2 = (lo * pitch) ** 2
    hi2 = (hi * pitch) ** 2
    for i, nbr_list in enumerate(nbrs):
        x1, y1 = points_xy[i]
        for j in nbr_list:
            if j <= i:
                continue
            x2, y2 = points_xy[j]
            dx = x2 - x1
            dy = y2 - y1
            d2 = dx * dx + dy * dy
            if d2 < lo2 or d2 > hi2:
                continue
            cv2.line(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 255, thickness)
    return canvas


# -----------------------------
# FFT-based lattice estimation and synthetic lattice generation
# -----------------------------

def fft_estimate_pitch_angle(x: np.ndarray,
                             top_k: int = 12,
                             min_rad_frac: float = 0.05,
                             max_rad_frac: float = 0.45,
                             peak_sep: int = 8) -> Tuple[Optional[float], Optional[float], np.ndarray, List[Tuple[int,int]]]:
    """Estimate lattice pitch (pixels) and angle (radians) from FFT magnitude.
    Returns (pitch, angle, fft_mag_vis, peak_coords).
    """
    H, W = x.shape
    # windowing to reduce boundary effects
    wy = np.hanning(H)[:, None]
    wx = np.hanning(W)[None, :]
    win = wy * wx
    X = np.fft.fftshift(np.fft.fft2(x * win))
    mag = np.abs(X)
    # annular mask
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    R = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmin = float(min_rad_frac * min(H, W))
    rmax = float(max_rad_frac * min(H, W))
    mask = (R >= rmin) & (R <= rmax)
    mag_f = mag * mask
    # Non-maximum suppression (simple): pick top-K separated peaks
    flat_idx = np.argsort(mag_f.ravel())[::-1]
    peaks: List[Tuple[int, int]] = []
    for idx in flat_idx:
        if mag_f.ravel()[idx] <= 0:
            break
        y0 = idx // W
        x0 = idx % W
        ok = True
        for (py, px) in peaks:
            if (y0 - py) ** 2 + (x0 - px) ** 2 < peak_sep ** 2:
                ok = False
                break
        if ok:
            peaks.append((y0, x0))
        if len(peaks) >= top_k:
            break
    # estimate radius (cycles/pixel) and angle
    frs = []
    angs = []
    for (y0, x0) in peaks:
        fy = (y0 - cy) / float(H)
        fx = (x0 - cx) / float(W)
        fr = np.sqrt(fx * fx + fy * fy)
        if fr <= 1e-6:
            continue
        frs.append(fr)
        ang = np.arctan2(fy, fx)
        # fold to [0, pi)
        ang = np.mod(ang, np.pi)
        angs.append(ang)
    if len(frs) == 0:
        return None, None, mag, []
    fr_med = float(np.median(frs))
    pitch = 1.0 / max(fr_med, 1e-6)
    if len(angs) == 0:
        return pitch, None, mag, peaks
    # pick representative angle (closest to 0 modulo 60deg)
    angs = np.array(angs, dtype=np.float32)
    base = float(angs[np.argmin(np.abs(angs))])
    return pitch, base, mag, peaks


def generate_hex_points(shape_hw: Tuple[int, int],
                        pitch: float,
                        angle: float,
                        offset_xy: Tuple[float, float]) -> np.ndarray:
    """Generate hex lattice points tiled over HxW using pitch, angle, and (ox,oy) offsets in unrotated coord.
    angle in radians. Returns points_xy array [M,2] (x,y).
    """
    H, W = shape_hw
    dx = float(pitch)
    dy = float(pitch * np.sqrt(3) / 2.0)
    ox, oy = offset_xy
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    pts: List[Tuple[float, float]] = []
    # bounds in unrotated lattice units
    # choose range safely large
    nx = int(np.ceil(W / dx)) + 4
    ny = int(np.ceil(H / dy)) + 4
    for j in range(-ny, ny + 1):
        y_u = j * dy + oy
        x_offset = (j % 2) * (dx / 2.0)
        for i in range(-nx, nx + 1):
            x_u = i * dx + x_offset + ox
            # rotate [x_u, y_u] around origin then translate to center
            xr = c * x_u - s * y_u
            yr = s * x_u + c * y_u
            xw = xr + cx
            yw = yr + cy
            if 0 <= xw < W and 0 <= yw < H:
                pts.append((xw, yw))
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.array(pts, dtype=np.float32)


def optimize_lattice_offset(resp: np.ndarray,
                            pitch: float,
                            angle: float,
                            steps: int = 15) -> Tuple[float, float]:
    """Search offsets in [0,dx)×[0,dy) maximizing sum of response at lattice points."""
    H, W = resp.shape
    dx = float(pitch)
    dy = float(pitch * np.sqrt(3) / 2.0)
    best_val = -1e18
    best_ox, best_oy = 0.0, 0.0
    for u in range(steps):
        ox = dx * (u / float(steps))
        for v in range(steps):
            oy = dy * (v / float(steps))
            pts = generate_hex_points((H, W), pitch, angle, (ox, oy))
            if pts.shape[0] == 0:
                continue
            xi = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, W - 1)
            yi = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, H - 1)
            val = float(resp[yi, xi].sum())
            if val > best_val:
                best_val = val
                best_ox, best_oy = ox, oy
    return best_ox, best_oy


def search_angle_from_resp(resp: np.ndarray,
                           pitch: float,
                           angle_min: float = 0.0,
                           angle_max: float = np.pi / 3.0,
                           num: int = 181,
                           steps: int = 12) -> Tuple[float, float, float]:
    """
    只有当fft没有检测到angle才会调用
    Brute-force search angle in [angle_min, angle_max] (hex symmetry) maximizing
    summed response over an optimized lattice offset. Returns (best_angle, ox, oy).
    """
    best_val = -1e18
    best_ang = angle_min
    best_ox, best_oy = 0.0, 0.0
    for k in range(num):
        ang = angle_min + (angle_max - angle_min) * (k / max(1, (num - 1)))
        ox, oy = optimize_lattice_offset(resp, pitch, ang, steps=steps)
        pts = generate_hex_points(resp.shape, pitch, ang, (ox, oy))
        if pts.shape[0] == 0:
            continue
        H, W = resp.shape
        xi = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, W - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, H - 1)
        val = float(resp[yi, xi].sum())
        if val > best_val:
            best_val = val
            best_ang = ang
            best_ox, best_oy = ox, oy
    return best_ang, best_ox, best_oy

def fit_scale_offset(y: np.ndarray,
                     y_hat: np.ndarray,
                     mask: Optional[np.ndarray] = None) -> Tuple[float, float, np.ndarray]:
    """
    Fit y ≈ s*y_hat + o in least squares sense.
    mask: [H,W] boolean, restrict fitting to relevant pixels (recommended).
    """
    yy = y.astype(np.float32)
    hh = y_hat.astype(np.float32)

    if mask is None:
        mask = np.ones_like(yy, dtype=bool)

    a = hh[mask].reshape(-1, 1)
    b = yy[mask].reshape(-1, 1)

    # Solve [a 1] [s o]^T = b
    A = np.concatenate([a, np.ones_like(a)], axis=1)  # [N,2]
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    s = float(x[0, 0])
    o = float(x[1, 0])

    y_fit = s * hh + o
    return s, o, y_fit.astype(np.float32)


def build_core_mask(points_xy: np.ndarray,
                    g: np.ndarray,
                    shape_hw: Tuple[int, int],
                    thr: float = 0.2) -> np.ndarray:
    """
    Build a mask of "relevant pixels" roughly covered by core spots,
    so scale fitting ignores large cladding-only regions.
    """
    H, W = shape_hw
    # Use binary kernel from g
    kb = (g > (thr * g.max())).astype(np.float32)
    ones = np.ones((points_xy.shape[0],), dtype=np.float32)
    imp = np.zeros((H, W), dtype=np.float32)

    xs = np.clip(np.round(points_xy[:, 0]).astype(np.int32), 0, W - 1)
    ys = np.clip(np.round(points_xy[:, 1]).astype(np.int32), 0, H - 1)
    np.add.at(imp, (ys, xs), ones)

    cov = fftconvolve(imp, kb, mode="same")
    return (cov > 0.5)


# -----------------------------
# Main
# -----------------------------

def detect_points_xy(args: argparse.Namespace,
                     img_gray: np.ndarray, outdir=None) -> Tuple[np.ndarray, np.ndarray, float, Optional[float], dict]:
    """Run lattice detection and return (y, points_xy, pitch, angle, debug)."""
    H, W = img_gray.shape
    # Preprocess for FFT and response
    y = preprocess(img_gray)
    if outdir is None:
        outdir = args.outdir
    cv2.imwrite(os.path.join(outdir, "y.png"), to_uint8(y))

    debug = {}
    points_xy = None
    pitch = None
    angle = None

    if args.detect_mode == "fft":
        # FFT estimate pitch and angle
        pitch_fft, angle_fft, fft_mag, peak_coords = fft_estimate_pitch_angle(
            y,
            top_k=args.fft_topk,
            min_rad_frac=args.fft_minrad_frac,
            max_rad_frac=args.fft_maxrad_frac,
            peak_sep=args.fft_peak_sep,
        )
        debug["pitch_fft"] = None if pitch_fft is None else float(pitch_fft)
        debug["angle_deg"] = None if angle_fft is None else float(np.degrees(angle_fft))
        debug["num_fft_peaks"] = int(len(peak_coords))

        # Save FFT magnitude (log scaled)
        mag = np.log1p(np.abs(fft_mag)).astype(np.float32)
        mag = mag / (mag.max() + 1e-8)
        cv2.imwrite(os.path.join(outdir, "fft_mag.png"), to_uint8(mag))

        # Mark peaks on FFT image for inspection
        fft_bgr = cv2.cvtColor(to_uint8(mag), cv2.COLOR_GRAY2BGR)
        for (py, px) in peak_coords:
            cv2.circle(fft_bgr, (int(px), int(py)), 4, (0, 0, 255), 1)
        cv2.imwrite(os.path.join(outdir, "fft_mag_peaks.png"), fft_bgr)

        if (pitch_fft is not None):
            pitch = float(pitch_fft)
            # Use DoG response for offset + angle optimization
            resp = dog_bandpass(y, sigma1=1.2, sigma2=4.0)
            resp = (resp - resp.min())
            resp = resp / (resp.max() + 1e-8)
            cv2.imwrite(os.path.join(outdir, "response.png"), to_uint8(resp))

            # If no reliable angle from FFT, search it in [0, 60°)
            if angle_fft is None:
                angle, ox, oy = search_angle_from_resp(
                    resp, pitch, angle_min=0.0, angle_max=np.pi / 3.0,
                    num=121, steps=int(max(8, args.offset_steps // 2))
                )
            else:
                angle = float(angle_fft)
                # 在一堆候选“晶格平移偏移 (ox, oy)”里做网格搜索，
                # 找出那个能让“六角晶格点”落在 resp 响应图高值区域最多的偏移。
                ox, oy = optimize_lattice_offset(resp, pitch, angle, steps=int(args.offset_steps))
            debug["offset_x"] = float(ox)
            debug["offset_y"] = float(oy)
            lattice_xy = generate_hex_points((H, W), pitch, angle, (ox, oy))

            # Build a robust score map to guide local search
            resp_dog = dog_bandpass(y, sigma1=1.2, sigma2=4.0)
            resp_dog = np.clip(resp_dog, 0.0, None)
            th = _local_tophat(y, radius=max(3, int(0.2 * pitch)))
            enh = normalize01(0.7 * resp_dog + 0.3 * th)
            # Matched filter near expected core radius; fuse blob+ring responses
            rad = max(2.0, float(0.25 * pitch))
            score_blob = _matched_filter_multiscale(enh, [0.7 * rad, 1.0 * rad, 1.3 * rad])
            # ring filter helps when cores appear as donuts due to defocus
            ksize = int(2 * np.ceil(3 * 1.2 * rad) + 1)
            ring = _ring_kernel(ksize, sigma_inner=0.6 * rad, sigma_outer=1.2 * rad)
            score_ring = cv2.filter2D(enh, -1, ring, borderType=cv2.BORDER_REPLICATE).astype(np.float32)
            # Normalize and fuse
            sb = normalize01(np.clip(_local_norm(score_blob, k=31), 0.0, None))
            sr = normalize01(np.clip(_local_norm(score_ring, k=31), 0.0, None))
            score = normalize01(0.9 * sb + 0.1 * sr)  # 0.7, 0.3 Image_20251130043828722_crop_1.png

            cv2.imwrite(os.path.join(outdir, "fft_guided_score.png"), to_uint8(score))

            # Guided refinement: ensure one point per lattice site
            search_r = 0.5 * pitch
            points_xy, peak_vals = guided_refine_points(score, lattice_xy, search_radius=search_r, exclude_border=2, orig=y)

            # De-duplicate overly dense local clusters (e.g., split peaks)
            min_sep = 0.5 * pitch
            points_xy, peak_vals, keep_idx = deduplicate_close_points(points_xy, peak_vals, min_sep=min_sep)

            # Score-driven additions: rescue strong peaks far from lattice predictions
            add_xy, add_vals = select_strong_score_peaks(
                score, points_xy, pitch,
                quantile=0.9975, sep_frac=0.45, max_frac=0.12
            )
            if add_xy.shape[0] > 0:
                points_xy = np.concatenate([points_xy, add_xy], axis=0)
                peak_vals = np.concatenate([peak_vals, add_vals], axis=0)
                points_xy, peak_vals, _ = deduplicate_close_points(points_xy, peak_vals, min_sep=min_sep)

            debug["dedup_min_sep"] = float(min_sep)
            debug["dedup_kept"] = int(points_xy.shape[0])
            debug["guided_search_radius"] = float(search_r)
            debug["guided_min_max"] = [float(peak_vals.min()) if peak_vals.size else 0.0,
                                       float(peak_vals.max()) if peak_vals.size else 0.0]

    # Fallback to spatial detection if needed
    if points_xy is None or points_xy.shape[0] == 0 or pitch is None:
        print("[Detect] Falling back to spatial peak detection (advanced)...")
        pts_adv, resp_vis, score_vis, pitch_est = detect_core_centers_spatial_advanced(y, hint_pitch=None, debug_outdir=args.outdir)
        if pts_adv.shape[0] > 0:
            points_xy = pts_adv
            pitch = float(pitch_est)
        else:
            # hard fallback to original simple detector
            det = run_core_detection(img_gray)
            points_xy = det.points_xy
            pitch = float(det.pitch)
            cv2.imwrite(os.path.join(outdir, "response.png"), to_uint8(det.response))
        debug["fallback_spatial"] = True
        angle = None
    else:
        debug["fallback_spatial"] = False

    return y, points_xy, float(pitch), angle, debug


def main():
    parser = argparse.ArgumentParser(description="Sanity check for S/R model on fiber honeycomb image.")
    parser.add_argument('--data_path', type=str, default="datasets/fibre/", help='path to blurry image')
    parser.add_argument("--image", type=str, default="Image_20251130053749926_crop_1.png", help="Path to honeycomb raw image (grayscale or RGB).")
    parser.add_argument("--outdir", default="results/fibre_SRout", help="Output directory.")
    parser.add_argument("--patch_scale", type=float, default=0.7, help="Patch radius scale relative to pitch.")
    parser.add_argument("--no_radial", action="store_true", help="Disable radial symmetrization of g.")
    parser.add_argument("--use_mean", action="store_true", help="Use mean instead of median when estimating g.")
    # Detection mode and FFT params
    parser.add_argument("--detect_mode", type=str, default="fft", choices=["fft", "spatial"],
                        help="Use frequency-domain lattice detection (fft) or local-spatial peaks (spatial)")
    parser.add_argument("--fft_topk", type=int, default=12, help="Top-K FFT peaks to consider")
    parser.add_argument("--fft_minrad_frac", type=float, default=0.05, help="Min radius fraction for FFT annulus mask")
    parser.add_argument("--fft_maxrad_frac", type=float, default=0.45, help="Max radius fraction for FFT annulus mask")
    parser.add_argument("--fft_peak_sep", type=int, default=8, help="Minimum pixel separation between FFT peaks")
    parser.add_argument("--offset_steps", type=int, default=20, help="Grid search steps for lattice offset optimization")
    args = parser.parse_args()

    ensure_dir(args.outdir)

    img_gray = read_gray(args.data_path+args.image)
    H, W = img_gray.shape
    print("H, W", H, W)

    y, points_xy, pitch, angle, debug = detect_points_xy(args, img_gray)

    # Save detection overlays
    overlay_pts = _draw_points(img_gray, points_xy, color=(0, 0, 255), r=4)
    cv2.imwrite(os.path.join(args.outdir, "points_overlay.png"), overlay_pts)
    canvas_pts = draw_points_on_blank((H, W), points_xy, radius=4, bg_value=255, color=(0, 0, 255))
    cv2.imwrite(os.path.join(args.outdir, "points_canvas.png"), canvas_pts)

    # Save points and debug
    # np.save(os.path.join(args.outdir, "core_points_xy.npy"), points_xy.astype(np.float32))
    debug["num_points"] = int(points_xy.shape[0])
    debug["pitch_final"] = float(pitch)
    if angle is not None:
        debug["angle_final_deg"] = float(np.degrees(angle))
    with open(os.path.join(args.outdir, "sr_debug.txt"), "w") as f:
        f.write(json.dumps(debug, indent=2))

    print(f"[Core Detection] points: {points_xy.shape[0]}, pitch≈{pitch:.2f}px")

    # Estimate template g
    tmpl = estimate_g_template(
        img_gray,
        points_xy,
        pitch=pitch,
        patch_scale=args.patch_scale,
        use_median=(not args.use_mean),
        enforce_radial=(not args.no_radial),
        max_patches=6000
    )
    g = tmpl.g
    print(f"[Template g] patch_size={tmpl.patch_size}, radius≈{tmpl.radius:.2f}px, n_patches={tmpl.n_patches}")
    cv2.imwrite(os.path.join(args.outdir, "g.png"), to_uint8(g))

    # Sampling (log window sigma fraction)
    c_obs = sampling_S(y, points_xy, g, phi_sigma_frac=0.25)
    # Visualize c_obs: save vector and spatial heatmap/overlay
    try:
        np.save(os.path.join(args.outdir, "c_obs.npy"), c_obs.astype(np.float32))
        # Normalize robustly to mitigate outliers
        lo = float(np.percentile(c_obs, 1.0))
        hi = float(np.percentile(c_obs, 99.0))
        denom = max(1e-8, hi - lo)
        c_norm = np.clip((c_obs - lo) / denom, 0.0, 1.0).astype(np.float32)
        # Impulse map then smooth a bit
        imp = np.zeros((H, W), dtype=np.float32)
        xs = np.clip(np.round(points_xy[:, 0]).astype(np.int32), 0, W - 1)
        ys = np.clip(np.round(points_xy[:, 1]).astype(np.int32), 0, H - 1)
        np.add.at(imp, (ys, xs), c_norm)
        imp_blur = cv2.GaussianBlur(imp, (0, 0), sigmaX=1.2, sigmaY=1.2)
        cv2.imwrite(os.path.join(args.outdir, "c_obs_map.png"), to_uint8(imp_blur))
        # Color overlay on original for quick inspection
        heat = cv2.applyColorMap(to_uint8(imp_blur), cv2.COLORMAP_JET)
        base = cv2.cvtColor(to_uint8(img_gray), cv2.COLOR_GRAY2BGR)
        over = cv2.addWeighted(base, 0.6, heat, 0.4, 0.0)
        cv2.imwrite(os.path.join(args.outdir, "c_obs_overlay.png"), over)
    except Exception as e:
        print("[c_obs] visualization skipped:", e)

    # Rendering baseline
    y_hat = rendering_R(points_xy, c_obs, g, (H, W))
    cv2.imwrite(os.path.join(args.outdir, "y_hat.png"), to_uint8(y_hat))

    # Fit scale & offset on core-covered pixels (important!)
    mask = build_core_mask(points_xy, g, (H, W), thr=0.5)
    cv2.imwrite(os.path.join(args.outdir, "mask.png"), (mask.astype(np.uint8) * 255))

    s, o, y_fit = fit_scale_offset(y, y_hat, mask=mask)
    cv2.imwrite(os.path.join(args.outdir, "y_fit.png"), to_uint8(y_fit))
    print(f"[Fit] s={s:.4f}, o={o:.4f}")

    # Metrics
    ncc_all = normalized_cross_correlation(y, y_fit)
    mse_all = float(np.mean((y - y_fit) ** 2))
    ncc_mask = normalized_cross_correlation(y[mask], y_fit[mask])
    mse_mask = float(np.mean((y[mask] - y_fit[mask]) ** 2))
    print(f"[Metrics] NCC(all)={ncc_all:.4f}, MSE(all)={mse_all:.6f}")
    print(f"[Metrics] NCC(mask)={ncc_mask:.4f}, MSE(mask)={mse_mask:.6f}")

    diff = np.abs(y - y_fit)
    cv2.imwrite(os.path.join(args.outdir, "diff.png"), to_uint8(diff))



    # Save points for debugging
    pts = points_xy.copy()
    # np.save(os.path.join(args.outdir, "core_points_xy.npy"), pts)

    # Visualization overlay
    overlay = cv2.cvtColor(to_uint8(y), cv2.COLOR_GRAY2BGR)
    for (x, yy) in pts[::max(1, pts.shape[0] // 2000)]:  # draw up to ~2000 points
        cv2.circle(overlay, (int(round(x)), int(round(yy))), 1, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(args.outdir, "cores_overlay.png"), overlay)

    print(f"[Done] Results saved to: {args.outdir}")


if __name__ == "__main__":
    main()
