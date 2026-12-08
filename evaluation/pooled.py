#!/usr/bin/env python3
"""Pooled (300-clip) FID/FVD over an explicit, cache-backed clip set.

Design goals
------------
* Explicit clip set: the runnable set is the intersection of every model
  directory and the GT root.  ``--auto`` picks that intersection instead of
  assuming segs 0..N-1.
* Resumable / extendable: per-(model, seg) features are cached as .npz, so
  re-running after new clips arrive only pays for the new clips.
* Protocol: full frames, generated [1:81] vs GT [0:80], Inception-2015 pool3
  2048-d, I3D K400 400-d on non-overlapping 16-frame windows at stride 16.
* ``--mode lip`` uses the training tight-lip definition (InsightFace buffalo_l
  5-kps mouth corners, s = max(16, 1.6 * mouth_width), median filter 13) and
  caches the GT lip features once so every model reuses them.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

import paths

FID_WEIGHTS = paths.INCEPTION_CKPT
FVD_WEIGHTS = paths.I3D_CKPT


# ------------------------------------------------------------------ primitives
def content_frames(path, generated):
    import cv2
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
    return np.stack(frames[1:] if generated else frames)


def fid_features(model, frames, device, batch_size=32):
    out = []
    with torch.no_grad():
        for s in range(0, len(frames), batch_size):
            x = torch.from_numpy(frames[s:s + batch_size]).to(device)
            x = x.permute(0, 3, 1, 2).float()
            pred = model(x, return_features=True)
            out.append(pred.reshape(pred.shape[0], -1).float().cpu().numpy())
    return np.concatenate(out)


def fvd_chunks(frames, clip_len=16, stride=16, resolution=224):
    import torch.nn.functional as F
    video = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0
    _, _, height, width = video.shape
    scale = resolution / min(height, width)
    target = ((resolution, int(np.ceil(width * scale))) if height < width
              else (int(np.ceil(height * scale)), resolution))
    video = F.interpolate(video, size=target, mode="bilinear", align_corners=False)
    _, _, height, width = video.shape
    top, left = (height - resolution) // 2, (width - resolution) // 2
    video = video[:, :, top:top + resolution, left:left + resolution]
    video = ((video - 0.5) * 2).contiguous()
    return [video[:, s:s + clip_len]
            for s in range(0, len(frames) - clip_len + 1, stride)]


def fvd_features(model, chunks, device, batch_size=4):
    out = []
    with torch.no_grad():
        for s in range(0, len(chunks), batch_size):
            x = torch.stack(chunks[s:s + batch_size]).to(device)
            out.append(model(x, rescale=False, resize=False,
                             return_features=True).float().cpu().numpy())
    return np.concatenate(out)


def frechet(first, second):
    from scipy import linalg
    mu1, sigma1 = np.mean(first, axis=0), np.cov(first, rowvar=False)
    mu2, sigma2 = np.mean(second, axis=0), np.cov(second, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean, _ = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
    if np.iscomplexobj(covmean):
        imag_max = float(np.max(np.abs(covmean.imag)))
        if imag_max > 1e-2:
            raise ValueError(f"imaginary component {imag_max}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2)
                 - 2 * np.trace(covmean))


# ------------------------------------------------------------------ clip sets
def segs_in_dir(directory):
    found = set()
    for path in glob.glob(os.path.join(directory, "seg_*.mp4")):
        stem = os.path.basename(path)[len("seg_"):-len(".mp4")]
        if stem.isdigit():
            found.add(int(stem))
    return found


def gt_segs(root):
    found = set()
    for path in glob.glob(os.path.join(root, "media", "seg_*", "clip.mp4")):
        stem = os.path.basename(os.path.dirname(path))[len("seg_"):]
        if stem.isdigit():
            found.add(int(stem))
    return found


# ------------------------------------------------------------------ lip crops
class LipExtractor:
    def __init__(self, device):
        from model.identity_eval import make_face_app
        from model.lip_common import crop_track, lip_of_kps
        from scipy.ndimage import median_filter
        self.app = make_face_app(device)
        self.crop_track = crop_track
        self.lip_of_kps = lip_of_kps
        self.median_filter = median_filter

    def track(self, frames):
        import cv2  # noqa: F401
        height, width = frames.shape[1:3]
        points = []
        for rgb in frames:
            faces = self.app.get(np.ascontiguousarray(rgb[:, :, ::-1]))
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) *
                       (f.bbox[3] - f.bbox[1]), default=None)
            if face is not None and face.kps is not None:
                points.append(self.lip_of_kps(face.kps, height, width))
            else:
                points.append(None)
        for index, point in enumerate(points):
            if point is not None:
                continue
            for distance in range(1, 20):
                if index - distance >= 0 and points[index - distance] is not None:
                    points[index] = points[index - distance]
                    break
                if index + distance < len(points) and points[index + distance] is not None:
                    points[index] = points[index + distance]
                    break
        fallback = width / 2, height * 0.65, width * 0.15
        array = np.array([p if p is not None else fallback for p in points],
                         dtype=np.float32)
        return np.stack([self.median_filter(array[:, i], size=13, mode="nearest")
                         for i in range(3)], axis=1)

    def crops(self, frames, track):
        pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        out = self.crop_track(pixels, track, out_size=299)
        return (out.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).to(
            torch.uint8).numpy()


# ------------------------------------------------------------------ per-clip
def load_or_compute(cache_path, compute):
    """Atomic per-clip feature cache: returns (fid, fvd) or (fid, None)."""
    if os.path.exists(cache_path):
        blob = np.load(cache_path)
        return blob["fid"], (blob["fvd"] if "fvd" in blob else None)
    fid, fvd = compute()
    payload = {"fid": fid}
    if fvd is not None:
        payload["fvd"] = fvd
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, cache_path)
    return fid, fvd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root", default=paths.EVAL_ROOT)
    ap.add_argument("--model", action="append", required=True,
                    help="name=dir containing seg_XXXXX.mp4")
    ap.add_argument("--segs", default="auto",
                    help="'auto' = intersection over all model dirs and GT, or an "
                         "explicit comma list")
    ap.add_argument("--mode", default="frame", choices=["frame", "lip"])
    ap.add_argument("--no-fvd", action="store_true")
    ap.add_argument("--cache-dir", default=os.path.join(paths.CACHE_DIR, "pooled_eval"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=os.path.join(paths.OUTPUT_DIR, "pooled_metrics.json"))
    args = ap.parse_args()
    dev = torch.device(args.device)
    os.makedirs(args.cache_dir, exist_ok=True)

    models = dict(spec.split("=", 1) for spec in args.model)
    if args.segs.strip() == "auto":
        common = gt_segs(args.gt_root)
        for name, directory in models.items():
            common = common & segs_in_dir(directory)
        segs = sorted(common)
    else:
        segs = sorted(int(v) for v in args.segs.split(",") if v.strip())
    if not segs:
        raise SystemExit("no clips in the requested set")
    print(f"[set] {args.mode} mode, {len(segs)} clips "
          f"({segs[0]}..{segs[-1]})", flush=True)

    fid_net = torch.jit.load(FID_WEIGHTS).eval().to(dev)
    fvd_net = None if args.no_fvd else torch.jit.load(FVD_WEIGHTS).eval().to(dev)
    lip = LipExtractor(dev) if args.mode == "lip" else None

    def features(frames):
        if lip is not None:
            frames = lip.crops(frames, lip.track(frames))
        f = fid_features(fid_net, frames, dev)
        v = None if fvd_net is None else fvd_features(fvd_net, fvd_chunks(frames), dev)
        return f, v

    # ---- GT (cached once, shared by every model in lip mode)
    gt_cache = os.path.join(args.cache_dir, args.mode, "gt")
    os.makedirs(gt_cache, exist_ok=True)
    gt_fid, gt_fvd = [], []
    for i, s in enumerate(segs):
        path = os.path.join(args.gt_root, "media", f"seg_{s:05d}", "clip.mp4")
        f, v = load_or_compute(
            os.path.join(gt_cache, f"seg_{s:05d}.npz"),
            lambda p=path: features(content_frames(p, False)))
        gt_fid.append(f)
        if v is not None:
            gt_fvd.append(v)
        if (i + 1) % 50 == 0:
            print(f"  gt {i + 1}/{len(segs)}", flush=True)
    gt_fid_all = np.concatenate(gt_fid)
    gt_fvd_all = np.concatenate(gt_fvd) if gt_fvd else None
    print(f"[gt] fid {gt_fid_all.shape}", flush=True)

    payload = {
        "protocol": {
            "mode": args.mode,
            "fid": "inception-2015-12-05 pool3 2048-d, 299x299, full frames",
            "fvd": "I3D Kinetics-400 400-d, 16-frame non-overlapping windows, "
                   "stride 16, 224 center crop",
            "frames": "generated[1:81] vs GT[0:80] (80 content frames per clip)",
            "aggregation": "pooled: every clip feature concatenated, one Frechet",
            "n_clips": len(segs),
        },
        "segs": [f"seg_{s:05d}" for s in segs],
        "models": {},
    }

    for name, directory in models.items():
        cache = os.path.join(args.cache_dir, args.mode, name)
        os.makedirs(cache, exist_ok=True)
        feats, vfeats, missing = [], [], []
        for i, s in enumerate(segs):
            path = os.path.join(directory, f"seg_{s:05d}.mp4")
            if not os.path.exists(path):
                missing.append(f"seg_{s:05d}")
                continue
            f, v = load_or_compute(
                os.path.join(cache, f"seg_{s:05d}.npz"),
                lambda p=path: features(content_frames(p, True)))
            feats.append(f)
            if v is not None:
                vfeats.append(v)
            if (i + 1) % 50 == 0:
                print(f"  {name} {i + 1}/{len(segs)}", flush=True)
        res = {"n_clips": len(feats), "fid_pooled": frechet(np.concatenate(feats),
                                                            gt_fid_all)}
        if vfeats and gt_fvd_all is not None:
            res["fvd_pooled"] = frechet(np.concatenate(vfeats), gt_fvd_all)
        if missing:
            res["missing"] = missing
        payload["models"][name] = res
        print(f"[{name}] " + " ".join(f"{k}={v:.3f}" for k, v in res.items()
                                      if isinstance(v, float)), flush=True)
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
