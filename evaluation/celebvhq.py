#!/usr/bin/env python3
"""CelebV-HQ evaluation -- exact 81 generated / 80 GT frames at 16 fps.

Clips come from the CelebV-HQ pairs directory (media/seg_XXXXX plus a cache/
holdout with the reference latent, audio embedding and conditioning y), so no
teacher trajectory cache is needed. Ranks shard the clip list so several GPUs
can share the work. Each rank writes report_rank<r>.json with one row per
(segment, model); evaluation/aggregate.py merges the shards and
evaluation/pooled.py supplies the pooled full-video FID/FVD.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from torchvision.io import write_video

import paths

from evaluation import metrics as eval_af
from trainer.dmd_rollout import rollout_grad_windows
from model.student import build_student, load_student_checkpoint, set_phase

ROOT = os.environ.get("EVAL_CVHQ_ROOT", paths.EVAL_ROOT)
CACHE = os.path.join(ROOT, "cache")
OUT = os.environ.get("EVAL_OUT", os.path.join(paths.OUTPUT_DIR, "eval_celebvhq"))
CKPT = os.environ.get("EVAL_CKPT", "")
AVATARFORCING = os.environ.get("EVAL_AVATARFORCING_CKPT", "")
VARIANTS = os.environ.get("EVAL_MODELS", "gt,step100").split(",")
os.makedirs(OUT, exist_ok=True)

_WEIGHT_CACHE = {}
_TAE_DECODER = None
_GT_TRACK_CACHE = {}
_STD_NET_CACHE = {}
EVAL_MAX_FID_FRAMES = 80   # GT source frames scored by FID
EVAL_VSHIFT = 15           # SyncNet temporal window


def _std_net(kind, device):
    key = (kind, str(device))
    if key not in _STD_NET_CACHE:
        from evaluation.std_metrics import load_fid_net, load_fvd_net
        loader = load_fid_net if kind == 'fid' else load_fvd_net
        _STD_NET_CACHE[key] = loader(device)
    return _STD_NET_CACHE[key]


def metric_fid_standard(gen_track, gt_track, device, notes):
    from evaluation.std_metrics import fid_features, frechet
    if len(gen_track.frames) != 81 or len(gt_track.frames) != 80:
        raise ValueError(f'FID expects 81 generated and 80 GT frames, got '
                         f'{len(gen_track.frames)} and {len(gt_track.frames)}')
    generated = fid_features(_std_net('fid', device), gen_track.frames[1:], device)
    target = fid_features(_std_net('fid', device), gt_track.frames, device)
    notes.append('fid: pytorch-fid 0.3.0 InceptionV3 pool3 2048-d, full frames, gen[1:81] vs gt[0:80]')
    return frechet(generated, target)


def metric_fvd_standard(gen_track, gt_track, device, notes):
    from evaluation.std_metrics import frechet, fvd_chunks, fvd_features
    if len(gen_track.frames) != 81 or len(gt_track.frames) != 80:
        raise ValueError(f'FVD expects 81 generated and 80 GT frames, got '
                         f'{len(gen_track.frames)} and {len(gt_track.frames)}')
    generated = fvd_features(_std_net('fvd', device), fvd_chunks(gen_track.frames[1:]), device)
    target = fvd_features(_std_net('fvd', device), fvd_chunks(gt_track.frames), device)
    notes.append('fvd: I3D Kinetics-400 400-d, 16-frame windows stride 16, 224 center crop')
    return frechet(generated, target)


def load_student_weights(pipe, path):
    if path not in _WEIGHT_CACHE:
        _WEIGHT_CACHE[path] = load_student_checkpoint(pipe, path)
    return _WEIGHT_CACHE[path]


def load_reference_weights(device):
    """AvatarForcing reference generator, for side-by-side comparison only."""
    if AVATARFORCING not in _WEIGHT_CACHE:
        sd = torch.load(AVATARFORCING, map_location="cpu", weights_only=False)
        _WEIGHT_CACHE[AVATARFORCING] = sd["generator"]
    if "official_pipe" not in _WEIGHT_CACHE:
        from pipeline import AvatarForcingInferencePipeline
        from model.student import load_config
        from utils.inject import _apply_lora
        cfg = load_config()
        official = AvatarForcingInferencePipeline(cfg, device=device)
        official.generator.model = _apply_lora(
            official.generator.model, cfg["models"]["lora"])
        official.generator.load_state_dict(_WEIGHT_CACHE[AVATARFORCING])
        official = official.to(device=device, dtype=torch.bfloat16)
        del official.text_encoder
        _WEIGHT_CACHE["official_pipe"] = official
    return _WEIGHT_CACHE["official_pipe"]


def save_latent_video(pipe, x, path):
    global _TAE_DECODER
    expected = 4 * (x.shape[1] - 1) + 1
    backend = os.environ.get("EVAL_DECODE", "wan").lower()
    if backend == "wan":
        with torch.no_grad():
            pv = pipe.vae.decode_to_pixel(x[:1], use_cache=False)[0]
        if pv.shape[0] != expected:
            raise RuntimeError(f"expected {expected} decoded frames, got {pv.shape[0]}")
        print(f"[decode] official Wan VAE: {pv.shape[0]} frames", flush=True)
        frames = ((pv.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).cpu()
        write_video(path, frames.permute(0, 2, 3, 1), fps=16)
        del pv, frames
        return
    if backend not in {"tae", "tae-probe"}:
        raise ValueError(f"unsupported EVAL_DECODE={backend}; use wan or tae-probe")
    print("[decode] TAEHV taew2_1: PROBE ONLY, not a formal evaluation", flush=True)
    if _TAE_DECODER is None:
        from evaluation.taehv import TAEHV
        _TAE_DECODER = TAEHV(
            checkpoint_path=paths.TAEHV_CKPT
        ).to(x.device).eval().requires_grad_(False)
    with torch.no_grad():
        pv = _TAE_DECODER.decode_video(
            x[:1].float(), parallel=True, show_progress_bar=False)[0]
    if pv.shape[0] != expected:
        raise RuntimeError(f"expected {expected} decoded frames, got {pv.shape[0]}")
    print(f"[decode] TAEHV taew2_1: {pv.shape[0]} frames", flush=True)
    frames = (pv.clamp(0, 1) * 255).to(torch.uint8).cpu()
    write_video(path, frames.permute(0, 2, 3, 1), fps=16)
    del pv, frames


def identity_drift(track, ref_bgr):
    infos = track.analyze()
    app = eval_af.get_face_app()
    faces = app.get(ref_bgr)
    ref_emb = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) *
                  (f.bbox[3] - f.bbox[1])).normed_embedding
    sims = [None if info["emb"] is None else float(np.dot(ref_emb, info["emb"]))
            for info in infos]
    first = [v for v in sims[:10] if v is not None]
    last = [v for v in sims[-10:] if v is not None]
    return {
        "identity_first10": float(np.mean(first)) if first else None,
        "identity_last10": float(np.mean(last)) if last else None,
        "identity_last_minus_first": (float(np.mean(last) - np.mean(first))
                                      if first and last else None),
    }


def gt_track(gt_video):
    t = _GT_TRACK_CACHE.get(gt_video)
    if t is not None:
        return t
    t = eval_af.FaceTrack(gt_video, cap=EVAL_MAX_FID_FRAMES)
    _GT_TRACK_CACHE[gt_video] = t
    while len(_GT_TRACK_CACHE) > 4:
        _GT_TRACK_CACHE.pop(next(iter(_GT_TRACK_CACHE)))
    return t


def capped_view(track, cap):
    if track.n <= cap:
        return track
    return eval_af.FaceTrack.from_frames(track.frames[:cap], track.fps,
                                         track.analyze()[:cap])


def evaluate_track(track, gt_video, ref_bgr, audio, device, model):
    """Metric suite over an already-decoded track (lets _score_video_dir.py score
    arbitrary baseline videos without touching the generation path)."""
    notes = []
    gt = gt_track(gt_video)
    dev = str(device)
    eval_af.get_syncnet(dev)
    metrics = {"n_frames": track.n, "fps": track.fps}
    metrics["csim"] = eval_af.metric_csim(track, ref_bgr, notes)
    conf, dist, offset = eval_af.metric_sync(track, audio, EVAL_VSHIFT, dev, notes)
    metrics.update(sync_conf=conf, sync_dist=dist, av_offset=offset)
    if model == "gt":
        notes.append("fid/fvd skipped: source-video self-comparison is not a generative score")
    else:
        # Protocol A uses all 81 frames: reference + 80 generated content frames.
        metrics["fid"] = metric_fid_standard(track, gt, dev, notes)
        metrics["fvd_i3d"] = metric_fvd_standard(track, gt, dev, notes)
    de, slope = eval_af.metric_deltae(track, notes)
    metrics["deltae_mean"] = de
    metrics["deltae_slope_per_s"] = slope
    metrics["adj_lpips"] = eval_af.metric_adj_lpips(track, dev, notes)
    metrics.update(identity_drift(track, ref_bgr))
    if metrics["csim"] is not None and metrics["sync_conf"] is not None:
        metrics["score_csim_plus_0p1_sync"] = metrics["csim"] + 0.1 * metrics["sync_conf"]
    return metrics, notes


def evaluate(video, gt_video, ref_bgr, audio, device, model):
    return evaluate_track(eval_af.FaceTrack(video), gt_video, ref_bgr, audio,
                          device, model)


def atomic_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--root", default=None, help="CelebV-HQ pairs dir (FF_EVAL_CVHQ)")
    ap.add_argument("--out", default=None, help="report output dir")
    ap.add_argument("--ckpt", default=None, help="student checkpoint")
    args = ap.parse_args()
    device = torch.device("cuda:0")

    global ROOT, OUT, CKPT
    if args.root:
        ROOT = args.root
    if args.out:
        OUT = args.out
        os.makedirs(OUT, exist_ok=True)
    if args.ckpt:
        CKPT = args.ckpt
    elif not CKPT:
        for candidate in (paths.DMD_CKPT, paths.WARMUP_CKPT):
            if os.path.exists(candidate):
                CKPT = candidate
                break
        else:
            raise SystemExit("pass --ckpt or set FF_DMD_CKPT")
    global CACHE
    CACHE = os.path.join(ROOT, "cache")

    dirs = sorted(glob.glob(os.path.join(ROOT, "media", "seg_*")))
    dirs = [d for d in dirs if os.path.exists(
        os.path.join(CACHE, f"seg_{int(os.path.basename(d).split('_')[1]):05d}.pt"))]
    limit = int(os.environ.get("EVAL_LIMIT", "0"))
    if limit > 0:
        dirs = dirs[:limit]
    chosen = dirs[args.rank::args.world_size]
    print(f"rank {args.rank}/{args.world_size}: {len(chosen)}/{len(dirs)} clips", flush=True)

    pipe = build_student(device)
    if os.environ.get("EVAL_DENOISE_STEPS"):
        steps = [int(value) for value in os.environ["EVAL_DENOISE_STEPS"].split(",")]
        pipe.denoise_steps = pipe._normalize_denoising_steps(
            steps, warp=getattr(pipe.args, "warp_denoising_step", False))
        pipe.denoising_step_list = pipe.denoise_steps
        print(f"[schedule] nominal={steps} actual={pipe.denoise_steps.tolist()}", flush=True)
    set_phase(pipe, "B")
    out = pipe.text_encoder([paths.PROMPT])["prompt_embeds"]
    pemb = out[0] if isinstance(out, list) else out
    pemb = pemb.to(device=device, dtype=torch.bfloat16)
    if pemb.dim() == 2:
        pemb = pemb.unsqueeze(0)
    del pipe.text_encoder
    torch.cuda.empty_cache()

    report_path = os.path.join(OUT, f"report_rank{args.rank}.json")
    report = {"segments": [], "aggregate": {}}
    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)
    report["config"] = {"eval_root": ROOT, "student_checkpoint": CKPT,
                        "models": VARIANTS, "generated_frames_required": 81,
                        "gt_source_frames": 80, "seed": 1234,
                        "visual_metrics": "inception2015_pool3_fullframe_i3d_k400"}
    done = {(r["seg"], r["model"]) for r in report["segments"]}

    for d in chosen:
        seg = int(os.path.basename(d).split("_")[1])
        gt_video = os.path.join(d, "clip.mp4")
        ref_bgr = eval_af.load_ref_bgr(os.path.join(d, "ref.jpg"))
        audio = eval_af.load_audio_16k(os.path.join(d, "audio.wav"))
        pack = torch.load(os.path.join(CACHE, f"seg_{seg:05d}.pt"),
                          map_location="cpu", weights_only=False)
        ref = pack["ref_latent"].to(device).reshape(1, 1, 16, 60, 104)
        cond = {"prompt_embeds": pemb,
                "audio_emb": pack["audio_emb"].to(device).unsqueeze(0),
                "y": pack["y"].to(device).unsqueeze(0)}
        del pack

        for model in VARIANTS:
            if (seg, model) in done:
                continue
            model_dir = os.path.join(OUT, model)
            os.makedirs(model_dir, exist_ok=True)
            video = os.path.join(model_dir, f"seg_{seg:05d}.mp4")
            if model == "gt":
                video = gt_video
            else:
                reuse = False
                if os.path.exists(video):
                    existing = eval_af.FaceTrack(video)
                    reuse = existing.n == 81
                    print(f"[video] {video}: {existing.n} frames; reuse={reuse}", flush=True)
                if not reuse:
                    if model == "avatarforcing":
                        active_pipe = load_reference_weights(device)
                    elif model == "teacher":
                        raise RuntimeError("no S2V teacher cache for CelebV-HQ")
                    else:
                        active_pipe = pipe
                        load_student_weights(active_pipe, CKPT)
                    active_pipe.kv_cache_clean = None
                    rng = torch.Generator(device=device).manual_seed(1234)
                    noise = torch.randn(1, 20, 16, 60, 104, generator=rng,
                                        device=device, dtype=torch.bfloat16)
                    committed = rollout_grad_windows(active_pipe, noise, cond, 5,
                                                     initial_latent=ref)
                    x = torch.cat([ref] + [c.detach() for c in committed], dim=1)
                    save_latent_video(active_pipe, x, video)
                    del committed, x, noise
                    active_pipe.kv_cache_clean = None
            torch.cuda.empty_cache()
            metrics, notes = evaluate(video, gt_video, ref_bgr, audio, device, model)
            row = {"seg": seg, "model": model, "video": video,
                   "metrics": metrics, "notes": notes}
            report["segments"].append(row)
            done.add((seg, model))
            atomic_json(report_path, report)
            print(f"EVAL_ROW {json.dumps(row)}", flush=True)
        del cond, ref
        torch.cuda.empty_cache()

    for model in VARIANTS:
        rows = [r for r in report["segments"] if r["model"] == model]
        if not rows:
            continue
        report["aggregate"][model] = {}
        for key in rows[0]["metrics"]:
            vals = [r["metrics"][key] for r in rows
                    if isinstance(r["metrics"].get(key), (int, float))]
            if vals:
                report["aggregate"][model][key] = {
                    "mean": float(np.mean(vals)),
                    "median": float(np.median(vals)),
                    "n": len(vals),
                }
    atomic_json(report_path, report)
    print(f"DONE rank{args.rank} rows={len(report['segments'])}", flush=True)


if __name__ == "__main__":
    main()
