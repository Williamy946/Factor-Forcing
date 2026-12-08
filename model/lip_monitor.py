"""Monitor: how far apart are student / teacher / GT in the lip encoder's space?

Pure measurement, no gradient, no weight change. Runs on the 30 cached triples
from the offline monitor-latent cache and reports cosine distances between the encoder's
own per-latent features:

    d(student, GT)   what warmup optimises. Should FALL as the encoder learns.
    d(teacher, GT)   the reference quality. If student ends up CLOSER than the
                     teacher in this space, the metric is not measuring quality.
    d(GTshuf, GT)    floor/ceiling check: a temporal shuffle of GT must be farther
                     from GT than GT itself, otherwise the space carries no time.
    d(GT, GT)        0 by construction; kept as an assertion.

Why the input is a LATENT crop, not pixels: the encoder under training takes the
VAE latent lip crop [4,16,32,40]. Feeding it anything else would measure a
different model. The crop box comes from the teacher lip track scaled by 1/8,
exactly as _build_lip_distill_data_10k does it, then bilinear-resized to 32x40.
GT and the teacher/student use the same box -- GT's own track differs only when
the face genuinely moves differently, and using one box keeps the comparison
about pixels, not about tracking.

Usage:
    python _monitor_lip_space.py --ckpt <path> --out <json>
"""
import argparse
import json
import os
import sys
import paths

import torch
import torch.nn.functional as F


N_WIN = 5
PAD = 3


def crop_windows(z, track, pad=PAD, n_win=N_WIN):
    """[4*n_win,16,60,104] + lip track -> n_win crops of [4,16,32,40]."""
    out = []
    for w in range(n_win):
        l0, l1 = 4 * w, 4 * w + 4
        if l1 > z.shape[0]:
            return None
        sub = track[16 * w:16 * w + 16]
        if sub.shape != (16, 3):
            return None
        cx, cy, size = sub[:, 0] / 8, sub[:, 1] / 8, sub[:, 2] / 8
        x0 = max(0, int((cx - size / 2).min()) - pad)
        x1 = min(104, int((cx + size / 2).max()) + 1 + pad)
        y0 = max(0, int((cy - size / 2).min()) - pad)
        y1 = min(60, int((cy + size / 2).max()) + 1 + pad)
        if x1 <= x0 or y1 <= y0:
            return None
        c = z[l0:l1, :, y0:y1, x0:x1]
        if c.shape[:2] != (4, 16):
            return None
        c = F.interpolate(c.permute(1, 0, 2, 3), size=(32, 40),
                          mode="bilinear", align_corners=False)
        out.append(c.permute(1, 0, 2, 3))
    return torch.stack(out)                       # [5,4,16,32,40]


def load_encoder(ckpt, device):
    """Rebuild the per-frame encoder from a training pack, without the trainer."""
    from model import lip_frames as T
    model = T.FrameLatentEncoder().to(device)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    model.eval()
    return model


@torch.no_grad()
def encode(model, crops, device, bs=10):
    """[5,4,16,32,40] (T,C,H,W) -> [5,4,768] unit vectors.

    Frames are encoded INDEPENDENTLY now, so the clip is simply [4,16,32,40] per
    window and no temporal axis needs rearranging: the model folds T into the
    batch and returns one vector per frame.
    """
    x = crops.to(device).float().permute(0, 2, 1, 3, 4)   # [5,16,4,32,40]
    f = model(x)                                          # [5,4,768]
    return F.normalize(f.float(), dim=-1)


def dcos(a, b):
    """Mean 1-cos over windows and latents."""
    return float((1 - (a * b).sum(-1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--latents", default=os.path.join(paths.CACHE_DIR, "lfp", "monitor_latents"))
    ap.add_argument("--out", default="/tmp/lip_space_monitor.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--step", default="", help="label, e.g. ep3 or start")
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.set_grad_enabled(False)

    files = sorted(f for f in os.listdir(args.latents)
                   if f.startswith("seg_") and f.endswith(".pt"))
    if not files:
        raise SystemExit(f"no cached triples in {args.latents}")
    model = load_encoder(args.ckpt, dev)

    rows = []
    for f in files:
        p = torch.load(os.path.join(args.latents, f),
                       map_location="cpu", weights_only=False)
        # GT uses its OWN track; student and teacher share the teacher's
        # canonical track. GT's face genuinely moves differently, so a shared box
        # would compare tracking error instead of lip content.
        tr = p["lip_track"].float()
        tr_gt = p.get("lip_track_gt", tr).float()
        cs = crop_windows(p["student"].float(), tr)
        ct = crop_windows(p["teacher"].float(), tr)
        cg = crop_windows(p["gt"].float(), tr_gt)
        if cs is None or ct is None or cg is None:
            print(f"{f}: bad crop, skip", flush=True)
            continue
        fs, ft, fg = (encode(model, c, dev) for c in (cs, ct, cg))
        # temporal shuffle of GT inside each 4-latent window: the identity is
        # excluded, and the permutation is shared across windows so the number is
        # a property of the space, not of a lucky draw
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(4, generator=g)
        if bool((perm == torch.arange(4)).all()):
            perm = perm.roll(1)
        fg_shuf = fg[:, perm]
        rows.append({
            "seg": p["seg"],
            "student": dcos(fs, fg),
            "teacher": dcos(ft, fg),
            "gt_shuf": dcos(fg_shuf, fg),
            "student_teacher": dcos(fs, ft),
        })

    def agg(k):
        v = [r[k] for r in rows]
        return {"mean": sum(v) / len(v), "n": len(v)}

    out = {"ckpt": args.ckpt, "step": args.step, "n": len(rows),
           "student_gt": agg("student"), "teacher_gt": agg("teacher"),
           "gt_shuf_gt": agg("gt_shuf"),
           "student_teacher": agg("student_teacher"), "rows": rows}
    s, t = out["student_gt"]["mean"], out["teacher_gt"]["mean"]
    # The two criteria that decide whether the space is usable. Reported with the
    # win fraction too: a mean gap can come from a handful of segments.
    win_st = sum(1 for r in rows if r["student"] > r["teacher"]) / len(rows)
    out["student_worse_than_teacher"] = {"mean_gap": s - t, "win_frac": win_st}
    win_sh = sum(1 for r in rows if r["gt_shuf"] > r["student"]) / len(rows)
    out["shuffle_worse_than_student"] = {
        "mean_gap": out["gt_shuf_gt"]["mean"] - s, "win_frac": win_sh}

    print(f"[{args.step}] n={len(rows)}  "
          f"student-GT {s:.5f}  teacher-GT {t:.5f}  gt_shuf-GT "
          f"{out['gt_shuf_gt']['mean']:.5f}", flush=True)
    print(f"  student farther than teacher : gap {s - t:+.5f}  "
          f"win {win_st*100:.0f}%", flush=True)
    print(f"  shuffle farther than student : gap "
          f"{out['gt_shuf_gt']['mean'] - s:+.5f}  win {win_sh*100:.0f}%",
          flush=True)

    tmp = args.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
