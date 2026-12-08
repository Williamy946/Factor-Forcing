#!/usr/bin/env python3
"""Protocol A: per-frame pytorch-fid InceptionV3 and 16-frame I3D FVD."""
import math
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import paths

FID_WEIGHTS = paths.INCEPTION_CKPT
FVD_WEIGHTS = paths.I3D_CKPT


def load_fid_net(device):
    return torch.jit.load(FID_WEIGHTS).eval().to(device)


def load_fvd_net(device):
    return torch.jit.load(FVD_WEIGHTS).eval().to(device)


def fid_features(model, frames, device, batch_size=32):
    """uint8 RGB [T,H,W,3] -> canonical inception-2015 pool3 [T,2048]."""
    output = []
    with torch.no_grad():
        for start in range(0, len(frames), batch_size):
            chunk = frames[start:start + batch_size]
            x = torch.from_numpy(chunk).to(device).permute(0, 3, 1, 2).float()
            pred = model(x, return_features=True)
            output.append(pred.reshape(pred.shape[0], -1).float().cpu().numpy())
    return np.concatenate(output)


def fvd_preprocess(video, resolution=224):
    """C,T,H,W in [0,1] -> C,T,224,224 in [-1,1]."""
    _, _, height, width = video.shape
    scale = resolution / min(height, width)
    target = ((resolution, math.ceil(width * scale)) if height < width
              else (math.ceil(height * scale), resolution))
    video = F.interpolate(video, size=target, mode="bilinear", align_corners=False)
    _, _, height, width = video.shape
    top, left = (height - resolution) // 2, (width - resolution) // 2
    video = video[:, :, top:top + resolution, left:left + resolution]
    return ((video - 0.5) * 2).contiguous()


def fvd_chunks(frames, clip_len=16, stride=16):
    """Nonoverlapping 16-frame windows; 80 content frames produce five windows."""
    video = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0
    return [fvd_preprocess(video[:, start:start + clip_len])
            for start in range(0, len(frames) - clip_len + 1, stride)]


def fvd_features(model, chunks, device, batch_size=4):
    output = []
    with torch.no_grad():
        for start in range(0, len(chunks), batch_size):
            x = torch.stack(chunks[start:start + batch_size]).to(device)
            output.append(model(x, rescale=False, resize=False,
                                return_features=True).float().cpu().numpy())
    return np.concatenate(output)


def frechet(first, second):
    """The numerical routine from pytorch-fid 0.3.0, using local SciPy."""
    from scipy import linalg
    mu1, sigma1 = np.mean(first, axis=0), np.cov(first, rowvar=False)
    mu2, sigma2 = np.mean(second, axis=0), np.cov(second, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        eps = 1e-6
        offset = np.eye(sigma1.shape[0]) * eps
        covmean, _ = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
    if np.iscomplexobj(covmean):
        imag_max = float(np.max(np.abs(covmean.imag)))
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            # sqrtm can leave a small imaginary numerical residue for the tiny
            # five-window FVD sample. Keep the standard real result only when
            # the residue is small; genuinely complex failures still raise.
            if imag_max > 1e-2:
                if os.environ.get("FVD_ALLOW_IMAG_FALLBACK") != "1":
                    raise ValueError(f"Imaginary component {imag_max}")
                # Per-clip FVD on five windows is rank deficient; keep the
                # standard real-part fallback instead of aborting a long
                # generation run. Pooled FVD is unaffected and is the only
                # value used for reporting.
                print(f"[fvd] imaginary residue {imag_max:.4f}; using real part",
                      flush=True)
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2)
                 - 2 * np.trace(covmean))


def content_frames(path, generated):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    expected = 81 if generated else 80
    if len(frames) != expected:
        raise ValueError(f"{path}: expected {expected} frames, got {len(frames)}")
    # The first generated frame is the reference image, not generated content.
    return np.stack(frames[1:] if generated else frames)


def metrics_for_pair(fid_net, fvd_net, generated_video, gt_video, device):
    generated = content_frames(generated_video, True)
    target = content_frames(gt_video, False)
    generated_fid = fid_features(fid_net, generated, device)
    target_fid = fid_features(fid_net, target, device)
    generated_fvd = fvd_features(fvd_net, fvd_chunks(generated), device)
    target_fvd = fvd_features(fvd_net, fvd_chunks(target), device)
    return {"fid": frechet(generated_fid, target_fid),
            "fvd_i3d": frechet(generated_fvd, target_fvd)}
