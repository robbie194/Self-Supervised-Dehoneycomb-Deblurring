import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image



def make_blend_window(h: int, w: int, kind: str = "hann", tukey_alpha: float = 0.5) -> np.ndarray:
    """
    返回 (h,w,1) 的 float32 权重窗：中心大、边缘小，用于无缝融合。
    kind:
      - "hann": 汉宁窗（边缘到 0，缝最少，可能稍微暗一点点但整体很稳）
      - "tukey": Tukey窗（alpha 越小越接近平顶窗，保留更多边缘信息）
      - "flat": 全 1（等价你现在的简单平均）
    """
    if kind == "flat":
        win = np.ones((h, w), dtype=np.float32)
        return win[..., None]

    if kind == "hann":
        wy = np.hanning(h).astype(np.float32)
        wx = np.hanning(w).astype(np.float32)
        win = np.outer(wy, wx).astype(np.float32)

    elif kind == "tukey":
        # 简单实现 tukey：两端余弦，中间平顶
        def tukey(n, alpha):
            if alpha <= 0:
                return np.ones(n, dtype=np.float32)
            if alpha >= 1:
                return np.hanning(n).astype(np.float32)
            x = np.linspace(0, 1, n, dtype=np.float32)
            w = np.ones(n, dtype=np.float32)
            t = alpha / 2.0
            left = x < t
            right = x > (1 - t)
            w[left] = 0.5 * (1 + np.cos(np.pi * (2 * x[left] / alpha - 1)))
            w[right] = 0.5 * (1 + np.cos(np.pi * (2 * x[right] / alpha - 2 / alpha + 1)))
            return w

        wy = tukey(h, tukey_alpha)
        wx = tukey(w, tukey_alpha)
        win = np.outer(wy, wx).astype(np.float32)

    else:
        raise ValueError(f"Unknown window kind: {kind}")

    # 避免全 0（比如 h/w 太小）
    win = np.maximum(win, 1e-6).astype(np.float32)
    return win[..., None]


CROP_DIR_RE = re.compile(r"^crop_\d+_y(\d+)_x(\d+)$")


def _imread_np(path: str) -> np.ndarray:
    """读图 -> numpy, 返回 (H,W) 或 (H,W,3) 的 uint8"""
    im = Image.open(path)
    # 统一到 L 或 RGB，避免 RGBA/16bit 之类乱七八糟
    if im.mode in ("I;16", "I", "F"):
        im = im.convert("L")
    elif im.mode == "RGBA":
        im = im.convert("RGB")
    elif im.mode not in ("L", "RGB"):
        # 其他模式一律转 RGB
        im = im.convert("RGB")
    return np.array(im)


def _ensure_3d(arr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    把 (H,W) -> (H,W,1) 便于统一计算
    return: (H,W,C), is_gray
    """
    if arr.ndim == 2:
        return arr[..., None], True
    if arr.ndim == 3:
        return arr, (arr.shape[2] == 1)
    raise ValueError(f"Unsupported image ndim: {arr.ndim}")


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """float/other -> uint8"""
    if arr.dtype == np.uint8:
        return arr
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def collect_patch_folders(root_dir: str) -> List[Tuple[str, int, int]]:
    """
    收集 root_dir 下所有 crop_xxx_yY_xX 文件夹
    return: [(abs_dir, y, x), ...]
    """
    items = []
    for name in os.listdir(root_dir):
        abs_path = os.path.join(root_dir, name)
        if not os.path.isdir(abs_path):
            continue
        if name == "debug_crops":
            continue
        m = CROP_DIR_RE.match(name)
        if not m:
            continue
        y = int(m.group(1))
        x = int(m.group(2))
        items.append((abs_path, y, x))

    # 排序：上到下、左到右
    items.sort(key=lambda t: (t[1], t[2]))
    return items


def stitch_from_results(
    root_dir: str,
    target_filename: str,
    output_path: Optional[str] = None,
    allow_missing: bool = True,
    blend: str = "hann",          # ✅ 新增：flat / hann / tukey
    tukey_alpha: float = 0.5,     # ✅ tukey 用
) -> np.ndarray:
    """
    把 root_dir 下每个 crop_* 文件夹里的 target_filename (如 x_31.png / y_fit.png) 拼成大图。
    重叠区域：默认平均融合。

    Args:
      root_dir: /results/fibre_joint
      target_filename: "x_31.png" / "y_fit.png" / ...
      output_path: 若提供就保存
      allow_missing: 某些 patch 没有该文件时是否跳过

    Return:
      stitched: (H,W) 或 (H,W,3) 的 uint8 numpy
    """
    patch_folders = collect_patch_folders(root_dir)

    if len(patch_folders) == 0:
        raise FileNotFoundError(f"No crop_* folders found under: {root_dir}")

    # 先找到第一张存在的 patch 图，确定 patch 尺寸和通道
    sample = None
    sample_info = None
    for folder, y, x in patch_folders:
        p = os.path.join(folder, target_filename)
        if os.path.exists(p):
            sample = _imread_np(p)
            sample_info = (folder, y, x, p)
            break
    if sample is None:
        raise FileNotFoundError(f"Cannot find any '{target_filename}' under crop_* folders.")

    sample3, is_gray = _ensure_3d(sample)
    ph, pw, pc = sample3.shape

    # 计算大图尺寸：max(y+ph), max(x+pw)
    max_y = 0
    max_x = 0
    for _, y, x in patch_folders:
        max_y = max(max_y, y + ph)
        max_x = max(max_x, x + pw)

    # 累加+权重（用于融合重叠）
    acc = np.zeros((max_y, max_x, pc), dtype=np.float32)
    wgt = np.zeros((max_y, max_x, 1), dtype=np.float32)

    missing = []
    used = 0

    # 在函数开头生成一次窗口（每个patch同尺寸）
    win = make_blend_window(ph, pw, kind=blend, tukey_alpha=tukey_alpha)  # (ph,pw,1)


    for folder, y, x in patch_folders:
        p = os.path.join(folder, target_filename)
        if not os.path.exists(p):
            if allow_missing:
                missing.append(p)
                continue
            raise FileNotFoundError(p)

        img = _imread_np(p)
        img3, _ = _ensure_3d(img)

        # 尺寸不一致就报错（通常说明你生成的 patch 尺寸或文件不对）
        if img3.shape[0] != ph or img3.shape[1] != pw or img3.shape[2] != pc:
            raise ValueError(
                f"Patch size/channel mismatch at {p}\n"
                f"Expected {(ph,pw,pc)}, got {img3.shape}"
            )

        y1 = y + ph
        x1 = x + pw

        # acc[y:y1, x:x1, :] += img3.astype(np.float32)
        # wgt[y:y1, x:x1, 0] += 1.0
        acc[y:y1, x:x1, :] += img3.astype(np.float32) * win
        wgt[y:y1, x:x1, 0] += win[..., 0]
        used += 1

    if used == 0:
        raise RuntimeError(f"No patches loaded for '{target_filename}' (all missing?).")

    # 避免除零
    wgt[wgt == 0] = 1.0
    out = acc / wgt

    out = _to_uint8(np.round(out))
    if is_gray:
        out = out[..., 0]  # (H,W)

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(out).save(output_path)
        print(f"[stitch] saved: {output_path} (used {used} patches, missing {len(missing)})")

    return out



if __name__ == "__main__":
    root = "./results/fibre_joint_good_tissue"

    # # 1) 拼接重建结果 x_31.png
    # stitch_from_results(
    #     root_dir=root,
    #     target_filename="x_31.png",
    #     output_path=os.path.join(root, "stitched_x_31.png"),
    # )
    #
    # # 2) 拼接过程图 y_fit.png
    # stitch_from_results(
    #     root_dir=root,
    #     target_filename="y_fit.png",
    #     output_path=os.path.join(root, "stitched_y_fit.png"),
    # )


    # 3) 拼接过程图 y_fit.png
    stitch_from_results(
        root_dir=root,
        target_filename="out_phi.png",
        output_path=os.path.join(root, "stitched_y_phi.png"),
    )
