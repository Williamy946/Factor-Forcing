"""Shared GT extraction and tight-lip ROI helpers (5-point landmarks)."""
import csv
import os
import paths

import numpy as np
import torch
import torch.nn.functional as F

PAIRS = paths.PAIRS
SINGLE = PAIRS
_MANIFEST = None


def manifest():
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = {int(r["seg_id"]): r for r in csv.DictReader(
            open(os.path.join(PAIRS, "manifest.csv")))}
    return _MANIFEST


def gt_frames(seg, n_frames=80):
    """Original GT frames [N,3,480,832] in [0,1], exact training convention."""
    import decord
    r = manifest()[int(seg)]
    vr = decord.VideoReader(r["source"])
    t0, t1 = float(r["t0"]), float(r["t1"])
    fps = vr.get_avg_fps()
    i0 = int(round(t0 * fps))
    i1 = min(int(round(t1 * fps)), len(vr))
    frames = vr.get_batch(np.arange(i0, i1))
    fr = frames.asnumpy() if hasattr(frames, "asnumpy") else frames.cpu().numpy()
    t = torch.from_numpy(fr).permute(0, 3, 1, 2).float() / 255.0
    n16 = max(int(round((i1 - i0) * 16.0 / fps)), 1)
    idx = np.minimum(np.round(np.arange(n16) * fps / 16.0).astype(int),
                     i1 - i0 - 1)
    t = t[idx]
    idx2 = np.minimum(np.round(np.arange(n_frames) * n16 / n_frames)
                      .astype(int), n16 - 1)
    t = t[idx2]
    h, w = t.shape[-2:]
    t = F.interpolate(t, scale_factor=480.0 / min(h, w), mode="bilinear",
                      align_corners=False)
    h2, w2 = t.shape[-2:]
    y0, x0 = (h2 - 480) // 2, (w2 - 832) // 2
    return t[..., y0:y0 + 480, x0:x0 + 832]


def lip_of_kps(kps, H, W, scale=1.6):
    """5-point kps -> tight lip (cx,cy,s) using the two mouth corners."""
    left, right = np.asarray(kps[3], float), np.asarray(kps[4], float)
    cx, cy = (left + right) / 2.0
    width = float(np.linalg.norm(left - right))
    s = max(16.0, min(scale * width, 2.0 * min(H, W)))
    cx = min(max(float(cx), s / 2), W - s / 2)
    cy = min(max(float(cy), s / 2), H - s / 2)
    return cx, cy, s


def build_lip_track(frames_u8, app, scale=1.6):
    from scipy.ndimage import median_filter
    H, W = frames_u8.shape[1:3]
    pts = []
    for fr in frames_u8:
        fs = app.get(fr)
        if fs:
            f = max(fs, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            if f.kps is not None:
                pts.append(lip_of_kps(f.kps, H, W, scale))
                continue
        pts.append(None)
    for i, p in enumerate(pts):
        if p is None:
            for j in range(1, 20):
                if i-j >= 0 and pts[i-j] is not None:
                    pts[i] = pts[i-j]
                    break
                if i+j < len(pts) and pts[i+j] is not None:
                    pts[i] = pts[i+j]
                    break
    arr = np.array([p if p is not None else (W/2, H*0.65, W*0.15)
                    for p in pts], dtype=np.float32)
    return np.stack([median_filter(arr[:, i], size=13, mode="nearest")
                     for i in range(3)], axis=1)


def crop_track(px, tr, out_size=224):
    """px [T,3,H,W] [0,1] + lip track -> [T,3,out,out] square crops."""
    H, W = px.shape[-2:]
    outs = []
    for j in range(px.shape[0]):
        idx = min(j, len(tr) - 1)
        cx, cy, s = [float(v) for v in tr[idx]]
        s = max(16.0, min(s, 2.0 * min(H, W)))
        cx = min(max(cx, s / 2), W - s / 2)
        cy = min(max(cy, s / 2), H - s / 2)
        x0, x1 = int(round(cx - s / 2)), int(round(cx + s / 2))
        y0, y1 = int(round(cy - s / 2)), int(round(cy + s / 2))
        fx0, fy0 = max(0, x0), max(0, y0)
        fx1, fy1 = min(W, x1), min(H, y1)
        c = px[j, :, fy0:fy1, fx0:fx1]
        outs.append(F.interpolate(c.unsqueeze(0), size=(out_size, out_size),
                                  mode="bilinear", align_corners=False)[0])
    return torch.stack(outs)
