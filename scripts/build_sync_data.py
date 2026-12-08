"""Build original (non-augmented) latent-SyncNet distillation data.

For each segment, decode GT/teacher/student latents with TAE, reproduce the
SyncNet-v2 mouth crop, and store raw (unnormalized) visual/audio embeddings.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from scipy.ndimage import median_filter

sys.path.insert(0, paths.ROOT)
sys.path.insert(0, paths.ROOT)

from evaluation import metrics as eval_af
import paths
from insightface.app import FaceAnalysis
from evaluation.taehv import TAEHV

ALLOWLIST = os.path.join(paths.DATA_DIR, "lfp", "filtered_allowlist.json")
GT_LAT = os.path.join(paths.CACHE_DIR, "lfp", "gt_latents")
STUDENT_LAT = os.path.join(paths.CACHE_DIR, "lfp", "student_latents")
META = paths.META_CACHE
ORIGINAL = paths.PAIRS
AVS = os.path.join(paths.DATA_DIR, "pairs_avspeech")
PANDA = os.path.join(paths.DATA_DIR, "pairs_panda")
_REF_VAE = None


def root_for(seg):
    if 10000 <= seg < 20000:
        return AVS, "avs"
    if 20000 <= seg < 30000:
        return PANDA, "panda"
    return ORIGINAL, "original"


def ref_latent(seg, root, device):
    global _REF_VAE
    meta_path = os.path.join(META, f"seg_{seg:05d}.pt")
    if os.path.exists(meta_path):
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        return meta["ref_latent"].float()
    if _REF_VAE is None:
        from utils.wan_wrapper import WanVAEWrapper
        _REF_VAE = WanVAEWrapper()
        _REF_VAE.model.to(device)
    from PIL import Image
    from torchvision import transforms
    img = Image.open(os.path.join(root, "media", f"seg_{seg:05d}", "ref.jpg")).convert("RGB")
    resize = transforms.Resize(480)
    crop = transforms.CenterCrop((480, 832))
    pv = transforms.ToTensor()(crop(resize(img)))
    pv = pv.unsqueeze(1).unsqueeze(0) * 2 - 1.0
    with torch.no_grad():
        ref = _REF_VAE.encode_to_latent(pv.to(device))[0, 0]
    return ref.float().cpu()


def load_z(seg, device):
    root, domain = root_for(seg)
    lat_dir = "latents_clean_v3_gradual" if domain == "original" else "latents_20"
    teacher_pack = torch.load(os.path.join(root, lat_dir, f"seg_{seg:05d}.pt"),
                              map_location="cpu", weights_only=False)
    gt = torch.load(os.path.join(GT_LAT, f"seg_{seg:05d}.pt"),
                    map_location="cpu", weights_only=False).float()
    student_path = os.path.join(STUDENT_LAT, f"seg_{seg:05d}.pt")
    if not os.path.exists(student_path):
        # Locked 30-segment test triples live in the monitor cache, not in the
        # train/val student generation pool.
        student_path = os.path.join(os.path.join(paths.CACHE_DIR, "lfp", "monitor_latents"),
                                    f"seg_{seg:05d}.pt")
    student_pack = torch.load(student_path, map_location="cpu", weights_only=False)
    ref = ref_latent(seg, root, device)
    out = {"gt": gt, "teacher": teacher_pack["x0"].permute(1, 0, 2, 3).float(),
           "student": student_pack["student"].float()}
    for name, z in out.items():
        if tuple(z.shape) != (20, 16, 60, 104) or not torch.isfinite(z).all():
            raise ValueError(f"seg {seg} invalid {name} latent {tuple(z.shape)}")
    if tuple(ref.shape) != (16, 60, 104) or not torch.isfinite(ref).all():
        raise ValueError(f"seg {seg} invalid ref latent")
    return out, ref


def sync_crops(frames, app):
    """Exact eval_af.crops224_sync convention from decoded RGB uint8 frames."""
    n = len(frames)
    s = np.full(n, np.nan)
    cx = np.full(n, np.nan)
    cy = np.full(n, np.nan)
    for i, frame in enumerate(frames):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        try:
            faces = app.get(bgr)
        except Exception:
            faces = []
        if faces:
            face = max(faces, key=lambda f: max(0.0, (f.bbox[2] - f.bbox[0])) *
                       max(0.0, (f.bbox[3] - f.bbox[1])))
            if float(face.det_score) >= 0.4:
                x0, y0, x1, y1 = face.bbox
                s[i] = max(x1 - x0, y1 - y0) / 2.0
                cx[i] = (x0 + x1) / 2.0
                cy[i] = (y0 + y1) / 2.0
    for arr in (s, cx, cy):
        idx = np.where(~np.isnan(arr))[0]
        if len(idx):
            arr[:idx[0]] = arr[idx[0]]
            arr[idx[-1] + 1:] = arr[idx[-1]]
            for a, b in zip(idx[:-1], idx[1:]):
                arr[a + 1:b] = arr[a]
    if np.isnan(s[0]):
        h, w = frames[0].shape[:2]
        s[:] = min(h, w) / 4.0
        cx[:] = w / 2.0
        cy[:] = h / 2.0
    k = 13 if n >= 13 else (n // 2 * 2 + 1)
    s = median_filter(s, size=k, mode="nearest")
    cx = median_filter(cx, size=k, mode="nearest")
    cy = median_filter(cy, size=k, mode="nearest")
    crops = []
    for i, img in enumerate(frames):
        bsi = int(s[i] * 1.8) + 2
        padded = np.pad(img, ((bsi, bsi), (bsi, bsi), (0, 0)),
                        "constant", constant_values=110)
        my, mx = cy[i] + bsi, cx[i] + bsi
        crop = padded[int(my - s[i]):int(my + s[i] * 1.8),
                      int(mx - s[i] * 1.4):int(mx + s[i] * 1.4)]
        crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR))
    return crops


def visual_embedding(crops, model, device):
    n25 = int(round(len(crops) / 16.0 * 25.0))
    idx25 = np.minimum(np.round(np.arange(n25) * 16.0 / 25.0).astype(int),
                       len(crops) - 1)
    last = n25 - 5
    feats = []
    with torch.no_grad():
        for i0 in range(0, last, 64):
            vs = range(i0, min(last, i0 + 64))
            batch = np.stack([np.stack([crops[idx25[v + k]] for k in range(5)], 0)
                              for v in vs], 0)[:, :, :, :, ::-1]
            x = torch.from_numpy(batch.astype(np.float32)).permute(0, 4, 1, 2, 3).to(device)
            feats.append(model.forward_lip(x).cpu())
    return torch.cat(feats)


def audio_embedding(wav_path, model, device):
    audio = eval_af.load_audio_16k(wav_path)
    audio16 = np.round(np.clip(audio, -1.0, 1.0) * 32767.0)
    mfcc = eval_af.mfcc_psf(audio16, 16000)
    cct = torch.from_numpy(mfcc.T).float().unsqueeze(0).unsqueeze(0)
    last = int(np.floor(len(audio16) / 640.0)) - 5
    feats = []
    with torch.no_grad():
        for i0 in range(0, last, 64):
            vs = range(i0, min(last, i0 + 64))
            x = torch.cat([cct[:, :, :, v * 4:v * 4 + 20] for v in vs], 0).to(device)
            feats.append(model.forward_aud(x).cpu())
    return torch.cat(feats)


def sync_metrics(visual, audio, vshift=15):
    win = 2 * vshift + 1
    padded = torch.nn.functional.pad(audio, (0, 0, vshift, vshift))
    distances = []
    for i in range(len(visual)):
        distances.append(torch.nn.functional.pairwise_distance(
            visual[[i]].repeat(win, 1), padded[i:i + win]))
    mdist = torch.mean(torch.stack(distances, 1), 1)
    minval, minidx = torch.min(mdist, 0)
    return {"sync_conf": float(torch.median(mdist) - minval),
            "sync_dist": float(minval), "av_offset": vshift - int(minidx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--segments", default="")
    ap.add_argument("--out", default=os.path.join(paths.DATA_DIR, "lfp", "sync_embeddings"))
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    os.makedirs(args.out, exist_ok=True)
    allow = json.load(open(ALLOWLIST))
    if args.segments:
        jobs = [int(x) for x in args.segments.split(",")]
    else:
        jobs = sorted(int(k) for k, v in allow.items() if v.get("ok"))[args.rank::args.world]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[rank {args.rank}] jobs={len(jobs)}", flush=True)
    tae = TAEHV(checkpoint_path=paths.TAEHV_CKPT) \
        .to(device).eval().requires_grad_(False)
    syncnet = eval_af.get_syncnet(str(device))
    app = FaceAnalysis(name="buffalo_l", root=os.path.join(paths.CACHE_DIR, "insightface"),
                       allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    done = skipped = 0
    t0 = time.time()
    for job_index, seg in enumerate(jobs, 1):
        output = os.path.join(args.out, f"seg_{seg:05d}.pt")
        if os.path.exists(output):
            done += 1
            continue
        ts = time.time()
        try:
            root, domain = root_for(seg)
            z, ref = load_z(seg, device)
            audio_path = os.path.join(root, "media", f"seg_{seg:05d}", "audio.wav")
            audio = audio_embedding(audio_path, syncnet, device)
            pack = {"cache_version": 1, "seg": int(seg), "domain": domain,
                    "decoder": "taehv_taew2_1", "crop": "syncnet_v2_bbox_median13",
                    "pixel_frames": 80, "ref_frames_removed": 1,
                    "dtype": "float16", "visual": {}, "metrics": {}}
            for name, z20 in z.items():
                z21 = torch.cat([ref.unsqueeze(0), z20], dim=0).unsqueeze(0).to(device)
                with torch.no_grad():
                    video = tae.decode_video(z21, parallel=True,
                                             show_progress_bar=False)[0, 1:]
                frames = (video.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255) \
                    .astype(np.uint8)
                crops = sync_crops(frames, app)
                visual = visual_embedding(crops, syncnet, device)
                nwin = min(len(visual), len(audio))
                visual = visual[:nwin]
                pack["visual"][name] = visual.half()
                pack["metrics"][name] = sync_metrics(visual, audio[:nwin])
                del z21, video, frames, crops, visual
            nwin = min(len(pack["visual"]["gt"]), len(audio))
            pack["audio"] = audio[:nwin].half()
            pack["sync_windows"] = nwin
            if nwin < 1:
                raise ValueError(f"seg {seg} has no aligned SyncNet windows")
            for key, value in pack["visual"].items():
                if not torch.isfinite(value.float()).all():
                    raise ValueError(f"seg {seg} non-finite {key} embedding")
            if not torch.isfinite(pack["audio"].float()).all():
                raise ValueError(f"seg {seg} non-finite audio embedding")
            tmp = output + f".tmp.pid{os.getpid()}"
            torch.save(pack, tmp)
            os.replace(tmp, output)
            done += 1
            print(f"[rank {args.rank}] {job_index}/{len(jobs)} seg {seg} "
                  f"win {nwin} sec {time.time() - ts:.2f} total {done} "
                  f"elapsed {(time.time() - t0) / 60:.1f}m "
                  f"metrics {pack['metrics']}", flush=True)
        except Exception as exc:
            skipped += 1
            print(f"[rank {args.rank}] SKIP seg {seg}: {type(exc).__name__}: {exc}",
                  flush=True)
    print(f"[rank {args.rank}] DONE saved={done} skipped={skipped} "
          f"minutes={(time.time() - t0) / 60:.1f}", flush=True)


if __name__ == "__main__":
    main()
