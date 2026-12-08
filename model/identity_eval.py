"""Independent identity-transfer evaluation on fixed student/teacher/GT triplets.

Pixel ArcFace is used only to build evaluation caches and anchors. This script
never trains or updates the student, and never treats teacher latents as GT.
"""
import argparse
import json
import math
import os
import re
import sys
import paths
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
if TRAIN_DIR not in sys.path:
    sys.path.insert(0, TRAIN_DIR)

from model.identity_proxy import IdentityLatentEncoder
from utils.wan_wrapper import WanVAEWrapper

DEFAULT_LATENTS = os.path.join(paths.CACHE_DIR, "lfp", "monitor_latents")
META_CACHE = paths.META_CACHE
REF_EMB_CACHE = os.path.join(paths.CACHE_DIR, "ref_emb")
DEFAULT_CACHE = os.path.join(paths.CACHE_DIR, "identity_transfer")
KINDS = ("student", "teacher", "gt")
PAD = 2
DET_SCORE_MIN = 0.4
CACHE_VERSION = 1


class SkipSegment(Exception):
    pass


def cache_path(cache_dir, seg, kind):
    return os.path.join(cache_dir, f"seg_{seg:05d}_{kind}.pt")


def validate_cache(seg, kind, pack):
    if not isinstance(pack, dict):
        raise ValueError("cache is not a dict")
    if pack.get("cache_version") != CACHE_VERSION:
        raise ValueError("cache version mismatch")
    if pack.get("seg") != seg or pack.get("source") != kind:
        raise ValueError("cache segment/source mismatch")
    shapes = {
        "emb_pl": (20, 512),
        "emb_px": (80, 512),
        "boxes_pl": (20, 4),
        "valid": (20,),
        "valid_px": (80,),
    }
    for key, shape in shapes.items():
        if key not in pack or not torch.is_tensor(pack[key]):
            raise ValueError(f"missing tensor field {key}")
        if tuple(pack[key].shape) != shape:
            raise ValueError(f"bad {key} shape {tuple(pack[key].shape)}")
    for key in ("emb_pl", "emb_px", "boxes_pl"):
        if pack[key].dtype != torch.float32 or not torch.isfinite(pack[key]).all():
            raise ValueError(f"{key} must be finite float32")
    if pack["valid"].dtype != torch.bool or pack["valid_px"].dtype != torch.bool:
        raise ValueError("validity masks must be bool")

    valid, valid_px = pack["valid"], pack["valid_px"]
    if not torch.equal(valid, valid_px.view(20, 4).any(dim=1)):
        raise ValueError("pixel/latent validity mismatch")
    for key, mask in (("emb_px", valid_px), ("emb_pl", valid)):
        value = pack[key]
        if value[~mask].abs().sum().item() != 0.0:
            raise ValueError(f"invalid {key} rows are nonzero")
        if mask.any():
            norms = value[mask].norm(dim=-1)
            if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4, rtol=0):
                raise ValueError(f"{key} rows are not normalized")
    if pack["boxes_pl"][~valid].abs().sum().item() != 0.0:
        raise ValueError("invalid boxes are nonzero")
    if valid.any():
        boxes = pack["boxes_pl"][valid]
        if not ((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])).all():
            raise ValueError("empty valid box")
        if (boxes[:, [0, 2]] < 0).any() or (boxes[:, [0, 2]] > 832).any() \
                or (boxes[:, [1, 3]] < 0).any() or (boxes[:, [1, 3]] > 480).any():
            raise ValueError("valid box is outside the pixel frame")

    sums = pack["emb_px"].view(20, 4, 512).masked_fill(
        ~valid_px.view(20, 4, 1), 0).sum(dim=1)
    counts = valid_px.view(20, 4).sum(dim=1).clamp(min=1).unsqueeze(1)
    means = F.normalize(sums / counts, dim=-1)
    if valid.any() and not torch.allclose(
            means[valid], pack["emb_pl"][valid], atol=1e-5, rtol=0):
        raise ValueError("emb_pl is not the normalized valid-pixel mean")
    return pack


def atomic_save_torch(pack, path):
    tmp = f"{path}.tmp.pid{os.getpid()}"
    try:
        torch.save(pack, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_save_json(pack, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.pid{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(pack, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def make_vae(device):
    previous = os.getcwd()
    os.chdir(TRAIN_DIR)
    try:
        vae = WanVAEWrapper().to(device)
    finally:
        os.chdir(previous)
    return vae.eval().requires_grad_(False)


def make_face_app(device):
    roots = [
        os.path.join(paths.CACHE_DIR, "insightface"),
        os.path.expanduser("~/.insightface"),
        "/tmp/af_eval_models",
    ]
    root = next((r for r in roots
                 if os.path.isdir(os.path.join(r, "models", "buffalo_l"))), None)
    if root is None:
        raise RuntimeError("InsightFace buffalo_l model directory not found")
    from insightface.app import FaceAnalysis

    if device.type == "cuda":
        ctx_id = device.index if device.index is not None else torch.cuda.current_device()
        providers = [
            ("CUDAExecutionProvider", {"device_id": int(ctx_id)}),
            "CPUExecutionProvider",
        ]
    else:
        ctx_id = -1
        providers = ["CPUExecutionProvider"]
    app = FaceAnalysis(
        name="buffalo_l",
        root=root,
        allowed_modules=["detection", "recognition"],
        providers=providers,
    )
    app.prepare(ctx_id=int(ctx_id), det_size=(640, 640))
    return app


@torch.no_grad()
def decode_rgb(z, ref, vae, device):
    if tuple(z.shape) != (20, 16, 60, 104):
        raise ValueError(f"bad latent shape {tuple(z.shape)}")
    if tuple(ref.shape) != (16, 60, 104):
        raise ValueError(f"bad ref_latent shape {tuple(ref.shape)}")
    z21 = torch.cat([ref.unsqueeze(0).float(), z.float()], dim=0)
    dtype = next(vae.model.parameters()).dtype
    px = vae.decode_to_pixel(
        z21.unsqueeze(0).to(device=device, dtype=dtype), use_cache=False)[0]
    if tuple(px.shape) != (81, 3, 480, 832):
        raise RuntimeError(f"expected 81 decoded frames before ref drop, got {tuple(px.shape)}")
    px = px[1:]
    px = (px.float().clamp(-1, 1) + 1) / 2
    rgb = np.rint(
        px.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0
    ).astype(np.uint8)
    if rgb.shape != (80, 480, 832, 3) or not np.isfinite(rgb).all():
        raise RuntimeError(f"bad decoded pixel array {rgb.shape}")
    return rgb


def build_cache(seg, kind, rgb, app):
    emb_px = np.zeros((80, 512), dtype=np.float32)
    boxes_px = np.zeros((80, 4), dtype=np.float32)
    valid_px = np.zeros(80, dtype=bool)
    for t in range(80):
        bgr = np.ascontiguousarray(rgb[t, :, :, ::-1])
        try:
            faces = app.get(bgr)
        except Exception:
            faces = []
        if not faces:
            continue
        face = max(
            faces,
            key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0]))
            * max(0.0, float(f.bbox[3] - f.bbox[1])),
        )
        if float(face.det_score) < DET_SCORE_MIN or face.normed_embedding is None:
            continue
        emb = np.asarray(face.normed_embedding, dtype=np.float32)
        box = np.asarray(face.bbox, dtype=np.float32)
        if emb.shape != (512,) or box.shape != (4,) \
                or not np.isfinite(emb).all() or not np.isfinite(box).all():
            continue
        box[[0, 2]] = np.clip(box[[0, 2]], 0, rgb.shape[2])
        box[[1, 3]] = np.clip(box[[1, 3]], 0, rgb.shape[1])
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8 or box[2] <= box[0] or box[3] <= box[1]:
            continue
        emb_px[t] = emb / norm
        boxes_px[t] = box
        valid_px[t] = True

    emb_pl = np.zeros((20, 512), dtype=np.float32)
    boxes_pl = np.zeros((20, 4), dtype=np.float32)
    valid = np.zeros(20, dtype=bool)
    for latent in range(20):
        sl = slice(4 * latent, 4 * latent + 4)
        mask = valid_px[sl]
        if not mask.any():
            continue
        mean = emb_px[sl][mask].mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm <= 1e-8:
            raise RuntimeError(
                f"seg {seg} {kind} latent {latent} has degenerate embedding mean")
        emb_pl[latent] = mean / norm
        boxes = boxes_px[sl][mask]
        boxes_pl[latent] = [
            boxes[:, 0].min(), boxes[:, 1].min(),
            boxes[:, 2].max(), boxes[:, 3].max(),
        ]
        valid[latent] = True
    return {
        "emb_pl": torch.from_numpy(emb_pl),
        "emb_px": torch.from_numpy(emb_px),
        "boxes_pl": torch.from_numpy(boxes_pl),
        "valid": torch.from_numpy(valid),
        "valid_px": torch.from_numpy(valid_px),
        "cache_version": CACHE_VERSION,
        "seg": int(seg),
        "source": kind,
    }


def latent_crop(z, box):
    if tuple(z.shape) != (16, 60, 104):
        raise ValueError(f"bad single-latent shape {tuple(z.shape)}")
    x0, y0, x1, y1 = [float(v) for v in box]
    lx0 = max(0, math.floor(x0 / 8.0) - PAD)
    ly0 = max(0, math.floor(y0 / 8.0) - PAD)
    lx1 = min(104, math.ceil(x1 / 8.0) + PAD)
    ly1 = min(60, math.ceil(y1 / 8.0) + PAD)
    if lx1 <= lx0 or ly1 <= ly0:
        raise RuntimeError(f"empty latent crop for pixel box {box.tolist()}")
    crop = z[:, ly0:ly1, lx0:lx1].float().unsqueeze(0)
    crop = F.interpolate(crop, size=(32, 40), mode="bilinear", align_corners=False)[0]
    return crop.to(torch.bfloat16)


@torch.no_grad()
def encode_crops(model, crops, device):
    outputs = []
    for start in range(0, len(crops), 128):
        x = crops[start:start + 128].to(device).float()
        context = torch.autocast("cuda", dtype=torch.bfloat16) \
            if device.type == "cuda" else nullcontext()
        with context:
            _, normalized_q = model(x)
        outputs.append(normalized_q.float().cpu())
    q = torch.cat(outputs) if outputs else torch.empty((0, 512), dtype=torch.float32)
    if q.shape != (len(crops), 512) or not torch.isfinite(q).all():
        raise RuntimeError(f"encoder returned invalid normalized_q shape/value {tuple(q.shape)}")
    if (q.norm(dim=-1) <= 1e-8).any():
        raise RuntimeError("encoder returned a zero embedding")
    return q


def cosine_rows(a, b):
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    return (a * b).sum(dim=-1).double().cpu().numpy()


def cosine_to_vector(a, b):
    return cosine_rows(a, b.reshape(1, -1).expand(len(a), -1))


def metric_report(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("metric values must be a nonempty finite vector")
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "per_latent": [float(v) for v in values],
    }


def normalized_embedding(value):
    emb = torch.as_tensor(value).float().cpu().reshape(-1)
    if emb.shape != (512,) or not torch.isfinite(emb).all() or emb.norm() <= 1e-8:
        raise ValueError("invalid 512-D reference embedding")
    return F.normalize(emb, dim=0)


def load_reference(seg, gt_cache):
    path = os.path.join(REF_EMB_CACHE, f"seg_{seg:05d}.pt")
    warning = None
    if os.path.isfile(path):
        try:
            pack = torch.load(path, map_location="cpu", weights_only=False)
            value = pack["emb"] if isinstance(pack, dict) else pack
            return normalized_embedding(value), "ref_emb_cache", None
        except Exception as exc:
            warning = f"invalid reference cache {path}: {type(exc).__name__}: {exc}"
    if bool(gt_cache["valid_px"][0]):
        try:
            ref = normalized_embedding(gt_cache["emb_px"][0])
            return ref, "gt_emb_px_0", warning
        except Exception as exc:
            detail = f"invalid GT emb_px[0]: {type(exc).__name__}: {exc}"
            warning = f"{warning}; {detail}" if warning else detail
    elif gt_cache["valid_px"][0].item() == False:
        detail = "reference cache missing/invalid and GT emb_px[0] is invalid"
        warning = f"{warning}; {detail}" if warning else detail
    return None, "unavailable", warning


def temporal_drift(curve, latent_indices):
    curve = np.asarray(curve, dtype=np.float64)
    indices = np.asarray(latent_indices, dtype=np.int64)
    first = curve[indices < 10]
    last = curve[indices >= 10]
    if not len(first) or not len(last):
        return None
    return float(last.mean() - first.mean())


def describe(values):
    array = np.asarray(
        [float(v) for v in values if v is not None and np.isfinite(v)],
        dtype=np.float64,
    )
    if not len(array):
        return {"n": 0, "mean": None, "median": None}
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
    }


def paired_arrays(a, b):
    pairs = [
        (float(x), float(y)) for x, y in zip(a, b)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)
    ]
    if not pairs:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    array = np.asarray(pairs, dtype=np.float64)
    return array[:, 0], array[:, 1]


def pearson(a, b):
    a, b = paired_arrays(a, b)
    if len(a) < 2 or a.std() <= 1e-12 or b.std() <= 1e-12:
        return None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 1.0 + (start + end - 1) / 2.0
        start = end
    return ranks


def spearman(a, b):
    a, b = paired_arrays(a, b)
    if len(a) < 2:
        return None
    return pearson(average_ranks(a), average_ranks(b))


def sign_agreement(a, b):
    a, b = paired_arrays(a, b)
    if not len(a):
        return None
    return float((np.sign(a) == np.sign(b)).mean())


def segment_metric(rows, section, kind, metric=None):
    values = []
    for row in rows:
        report = row[section][kind]
        if metric is not None:
            report = report[metric]
        values.append(report["mean"])
    return values


def pooled_metric(rows, section, kind, metric=None):
    values = []
    for row in rows:
        report = row[section][kind]
        if metric is not None:
            report = report[metric]
        values.extend(report["per_latent"])
    return values


def reference_summary(rows, kind):
    entries = [
        row["reference"][kind] for row in rows
        if row["reference"].get(kind) is not None
    ]
    curve_a, curve_b = [], []
    for entry in entries:
        curve_a.extend(entry["surrogate_curve"])
        curve_b.extend(entry["pixel_curve"])
    surrogate_drift = [entry["surrogate_drift"] for entry in entries]
    pixel_drift = [entry["pixel_drift"] for entry in entries]
    drift_a, drift_b = paired_arrays(surrogate_drift, pixel_drift)
    sources = {}
    for row in rows:
        if row["reference"].get(kind) is not None:
            source = row["reference"]["source"]
            sources[source] = sources.get(source, 0) + 1
    return {
        "n_segments": len(entries),
        "n_drift_segments": int(len(drift_a)),
        "ref_sources": sources,
        "curve_mae": describe([entry["curve_mae"] for entry in entries]),
        "curve_pearson_per_segment": describe(
            [entry["curve_pearson"] for entry in entries]),
        "curve_pearson_pooled": pearson(curve_a, curve_b),
        "surrogate_drift": describe(surrogate_drift),
        "pixel_drift": describe(pixel_drift),
        "drift_mae": float(np.abs(drift_a - drift_b).mean()) if len(drift_a) else None,
        "drift_sign_agreement": sign_agreement(drift_a, drift_b),
        "drift_pearson": pearson(drift_a, drift_b),
    }


def make_summary(rows):
    summary = {
        "n_segments": len(rows),
        "n_common_valid_latents": int(sum(row["n_valid"] for row in rows)),
        "fidelity_cos": {},
        "to_gt": {},
        "student_minus_teacher_gap": {},
        "reference": {},
    }
    for kind in KINDS:
        summary["fidelity_cos"][kind] = {
            "per_segment": describe(segment_metric(rows, "fidelity_cos", kind)),
            "pooled": describe(pooled_metric(rows, "fidelity_cos", kind)),
        }
    for kind in ("student", "teacher"):
        summary["to_gt"][kind] = {}
        for metric in ("surrogate", "pixel"):
            summary["to_gt"][kind][metric] = {
                "per_segment": describe(segment_metric(rows, "to_gt", kind, metric)),
                "pooled": describe(pooled_metric(rows, "to_gt", kind, metric)),
            }
    summary["gt_shuffle"] = {}
    for metric in ("surrogate", "pixel"):
        summary["gt_shuffle"][metric] = {
            "per_segment": describe(segment_metric(rows, "gt_shuffle", metric)),
            "pooled": describe(pooled_metric(rows, "gt_shuffle", metric)),
        }
    summary["encoder_to_gt"] = {}
    for kind in ("student", "teacher"):
        summary["encoder_to_gt"][kind] = {
            "per_segment": describe(segment_metric(rows, "encoder_to_gt", kind)),
            "pooled": describe(pooled_metric(rows, "encoder_to_gt", kind)),
        }
    summary["learning_headroom"] = {}
    for key in ("student_encoder", "teacher_encoder", "student_pixel", "teacher_pixel"):
        values = [row["learning_headroom"][key] for row in rows]
        summary["learning_headroom"][key] = describe(values)
        summary["learning_headroom"][key]["positive_fraction"] = (
            float((np.asarray(values) > 0).mean()) if values else None)
    surrogate_gap = [row["gap"]["surrogate"] for row in rows]
    encoder_gap = [row["gap"]["encoder"] for row in rows]
    pixel_gap = [row["gap"]["pixel"] for row in rows]
    summary["student_minus_teacher_gap"] = {
        "surrogate": describe(surrogate_gap),
        "encoder": describe(encoder_gap),
        "pixel": describe(pixel_gap),
        "direction_agreement": sign_agreement(surrogate_gap, pixel_gap),
        "encoder_pixel_direction_agreement": sign_agreement(encoder_gap, pixel_gap),
        "pearson": pearson(surrogate_gap, pixel_gap),
        "spearman": spearman(surrogate_gap, pixel_gap),
        "encoder_pixel_pearson": pearson(encoder_gap, pixel_gap),
        "encoder_pixel_spearman": spearman(encoder_gap, pixel_gap),
    }
    for kind in ("student", "teacher"):
        summary["reference"][kind] = reference_summary(rows, kind)
    return summary


def load_triplet(path, seg):
    pack = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(pack, dict):
        raise ValueError("triplet is not a dict")
    if "seg" in pack:
        packed_seg = torch.as_tensor(pack["seg"]).item()
        if int(packed_seg) != seg:
            raise ValueError(f"triplet seg mismatch: {packed_seg} != {seg}")
    latents = {}
    for kind in KINDS:
        if kind not in pack or not torch.is_tensor(pack[kind]):
            raise ValueError(f"missing tensor triplet field {kind}")
        z = pack[kind].float().cpu()
        if tuple(z.shape) != (20, 16, 60, 104):
            raise ValueError(f"bad {kind} latent shape {tuple(z.shape)}")
        if not torch.isfinite(z).all():
            raise ValueError(f"non-finite {kind} latent")
        latents[kind] = z
    return pack, latents


def load_ref_latent(seg):
    path = os.path.join(META_CACHE, f"seg_{seg:05d}.pt")
    pack = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(pack, dict) or "ref_latent" not in pack:
        raise ValueError(f"missing ref_latent in {path}")
    ref = pack["ref_latent"].float().cpu()
    if tuple(ref.shape) != (16, 60, 104) or not torch.isfinite(ref).all():
        raise ValueError(f"bad ref_latent in {path}: {tuple(ref.shape)}")
    return ref


def evaluate_segment(seg, args, model, device, runtime):
    triplet_path = os.path.join(args.latents, f"seg_{seg:05d}.pt")
    triplet, latents = load_triplet(triplet_path, seg)
    caches, cache_info = {}, {}
    ref = None
    for kind in KINDS:
        path = cache_path(args.cache_dir, seg, kind)
        existed = os.path.isfile(path)
        if existed:
            try:
                pack = torch.load(path, map_location="cpu", weights_only=False)
                caches[kind] = validate_cache(seg, kind, pack)
                cache_info[kind] = {"path": path, "reused": True}
                continue
            except Exception as exc:
                print(f"[seg {seg:05d}] rebuilding invalid {kind} cache: "
                      f"{type(exc).__name__}: {exc}", flush=True)
        if ref is None:
            ref = load_ref_latent(seg)
        if runtime["vae"] is None:
            runtime["vae"] = make_vae(device)
        if runtime["app"] is None:
            runtime["app"] = make_face_app(device)
        rgb = decode_rgb(latents[kind], ref, runtime["vae"], device)
        pack = build_cache(seg, kind, rgb, runtime["app"])
        del rgb
        caches[kind] = validate_cache(seg, kind, pack)
        atomic_save_torch(pack, path)
        cache_info[kind] = {"path": path, "reused": False, "rebuilt": existed}

    valid_counts = {kind: int(caches[kind]["valid"].sum()) for kind in KINDS}
    common = caches["student"]["valid"] & caches["teacher"]["valid"] & caches["gt"]["valid"]
    latent_indices = common.nonzero(as_tuple=False).flatten().tolist()
    if len(latent_indices) < 4:
        raise SkipSegment(
            f"only {len(latent_indices)} three-way valid latents; "
            f"individual valid counts={valid_counts}; require >=4")

    q, pixel = {}, {}
    for kind in KINDS:
        crops = torch.stack([
            latent_crop(latents[kind][latent], caches[kind]["boxes_pl"][latent])
            for latent in latent_indices
        ])
        q[kind] = encode_crops(model, crops, device)
        pixel[kind] = caches[kind]["emb_pl"][latent_indices].float()

    row = {
        "seg": int(seg),
        "student_ckpt": (str(triplet["student_ckpt"])
                         if triplet.get("student_ckpt") is not None else None),
        "latent_indices": [int(v) for v in latent_indices],
        "n_valid": len(latent_indices),
        "individual_valid_counts": valid_counts,
        "cache": cache_info,
        "fidelity_cos": {},
        "to_gt": {},
        "reference": {},
    }
    for kind in KINDS:
        row["fidelity_cos"][kind] = metric_report(cosine_rows(q[kind], pixel[kind]))

    for kind in ("student", "teacher"):
        surrogate = 1.0 - cosine_rows(q[kind], pixel["gt"])
        pixel_truth = 1.0 - cosine_rows(pixel[kind], pixel["gt"])
        row["to_gt"][kind] = {
            "surrogate": metric_report(surrogate),
            "pixel": metric_report(pixel_truth),
        }
    row["gap"] = {
        "surrogate": float(
            row["to_gt"]["student"]["surrogate"]["mean"]
            - row["to_gt"]["teacher"]["surrogate"]["mean"]),
        "pixel": float(
            row["to_gt"]["student"]["pixel"]["mean"]
            - row["to_gt"]["teacher"]["pixel"]["mean"]),
    }

    # Identity must be invariant to temporal order: shuffling GT frames must not
    # make GT look like a different person. Compare this SAME-PERSON distance
    # against different-source pairs, rather than treating shuffle as a negative.
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(len(latent_indices), generator=g)
    if len(latent_indices) > 1 and bool((perm == torch.arange(len(perm))).all()):
        perm = perm.roll(1)
    row["gt_shuffle"] = {
        "surrogate": metric_report(1.0 - cosine_rows(q["gt"][perm], q["gt"])),
        "pixel": metric_report(1.0 - cosine_rows(pixel["gt"][perm], pixel["gt"])),
    }

    # Headroom is only meaningful WITHIN one representation space. In particular,
    # do not subtract E(GT-shuffle)-E(GT) from E(student)-pixel-GT.
    row["encoder_to_gt"] = {}
    for kind in ("student", "teacher"):
        row["encoder_to_gt"][kind] = metric_report(
            1.0 - cosine_rows(q[kind], q["gt"]))
    row["gap"]["encoder"] = float(
        row["encoder_to_gt"]["student"]["mean"]
        - row["encoder_to_gt"]["teacher"]["mean"])
    row["learning_headroom"] = {
        "student_encoder": float(
            row["encoder_to_gt"]["student"]["mean"]
            - row["gt_shuffle"]["surrogate"]["mean"]),
        "teacher_encoder": float(
            row["encoder_to_gt"]["teacher"]["mean"]
            - row["gt_shuffle"]["surrogate"]["mean"]),
        "student_pixel": float(
            row["to_gt"]["student"]["pixel"]["mean"]
            - row["gt_shuffle"]["pixel"]["mean"]),
        "teacher_pixel": float(
            row["to_gt"]["teacher"]["pixel"]["mean"]
            - row["gt_shuffle"]["pixel"]["mean"]),
    }

    ref_emb, ref_source, ref_warning = load_reference(seg, caches["gt"])
    row["reference"] = {"source": ref_source}
    if ref_warning:
        row["reference"]["warning"] = ref_warning
    if ref_emb is not None:
        for kind in ("student", "teacher"):
            surrogate_curve = cosine_to_vector(q[kind], ref_emb)
            pixel_curve = cosine_to_vector(pixel[kind], ref_emb)
            row["reference"][kind] = {
                "surrogate_curve": [float(v) for v in surrogate_curve],
                "pixel_curve": [float(v) for v in pixel_curve],
                "curve_mae": float(np.abs(surrogate_curve - pixel_curve).mean()),
                "curve_pearson": pearson(surrogate_curve, pixel_curve),
                "surrogate_drift": temporal_drift(surrogate_curve, latent_indices),
                "pixel_drift": temporal_drift(pixel_curve, latent_indices),
            }
    else:
        row["reference"]["student"] = None
        row["reference"]["teacher"] = None
    return row


def discover_segments(latents_dir, limit):
    segments = []
    for name in os.listdir(latents_dir):
        match = re.fullmatch(r"seg_(\d{5})\.pt", name)
        if match:
            segments.append(int(match.group(1)))
    segments = sorted(set(segments))[:limit]
    if not segments:
        raise RuntimeError(f"no seg_XXXXX.pt files found in {latents_dir}")
    return segments


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--latents", default=DEFAULT_LATENTS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE)
    parser.add_argument(
        "--shard", type=int, choices=(0, 1), default=0,
        help="two-way shard; run shards 0 and 1 to cover all selected segments")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        torch.cuda.set_device(device)
    torch.set_grad_enabled(False)

    checkpoint = torch.load(args.encoder, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "arch" not in checkpoint or "model" not in checkpoint:
        raise ValueError("encoder checkpoint must contain arch and model")
    model = IdentityLatentEncoder(**checkpoint["arch"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().requires_grad_(False)
    encoder_epoch = checkpoint.get("epoch")
    if torch.is_tensor(encoder_epoch) and encoder_epoch.numel() == 1:
        encoder_epoch = encoder_epoch.item()
    if isinstance(encoder_epoch, np.generic):
        encoder_epoch = encoder_epoch.item()

    os.makedirs(args.cache_dir, exist_ok=True)
    selected = discover_segments(args.latents, args.limit)
    assigned = selected[args.shard::2]
    print(f"selected={len(selected)} assigned_shard_{args.shard}={len(assigned)} "
          f"encoder_epoch={encoder_epoch}", flush=True)
    runtime = {"vae": None, "app": None}
    rows, skipped = [], []
    for seg in assigned:
        try:
            row = evaluate_segment(seg, args, model, device, runtime)
            rows.append(row)
            print(f"[seg {seg:05d}] ok common_valid={row['n_valid']}/20", flush=True)
        except SkipSegment as exc:
            skipped.append({"seg": seg, "status": "skipped", "reason": str(exc)})
            print(f"[seg {seg:05d}] SKIP {exc}", flush=True)
        except Exception as exc:
            skipped.append({
                "seg": seg,
                "status": "failed",
                "error_type": type(exc).__name__,
                "reason": str(exc),
            })
            print(f"[seg {seg:05d}] FAIL {type(exc).__name__}: {exc}", flush=True)

    result = {
        "encoder": os.path.abspath(args.encoder),
        "encoder_epoch": encoder_epoch,
        "encoder_arch": model.arch,
        "latents": os.path.abspath(args.latents),
        "cache_dir": os.path.abspath(args.cache_dir),
        "device": str(device),
        "limit": args.limit,
        "shard": args.shard,
        "num_shards": 2,
        "selected_segments": selected,
        "assigned_segments": assigned,
        "actual_used_segments": [row["seg"] for row in rows],
        "rows": rows,
        "skipped": skipped,
        "summary": make_summary(rows),
        "definitions": {
            "valid_latents": "intersection of student, teacher, and GT valid masks; <4 skips the segment",
            "fidelity_cos": "cos(encoder normalized_q, source's own per-latent pixel ArcFace)",
            "surrogate_to_gt": "1-cos(encoder normalized_q, GT per-latent pixel ArcFace)",
            "pixel_to_gt": "1-cos(source per-latent pixel ArcFace, GT per-latent pixel ArcFace)",
            "gt_shuffle": "same-person temporal-order invariance: 1-cos(GT shuffled, GT original); should be small relative to different-source distances",
            "gap": "per-segment student mean loss minus teacher mean loss on identical latents",
            "reference_drift": "mean cosine at latent indices 10..19 minus mean at indices 0..9",
            "correlations": "across per-segment values; null for <2 pairs or zero variance",
            "summary_aggregation": "per_segment weights segments equally; pooled weights each valid latent equally",
            "sign_agreement": "fraction with equal numpy.sign values; exact zero is a distinct sign",
        },
    }
    atomic_save_json(result, args.out)
    console = {
        "encoder_epoch": encoder_epoch,
        "selected_segments": len(selected),
        "assigned_segments": len(assigned),
        "actual_used_segments": len(rows),
        "skipped_or_failed_segments": len(skipped),
        "summary": result["summary"],
    }
    print(json.dumps(console, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
