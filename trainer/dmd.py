"""Stage 2: distribution matching distillation (DMD) for the Factor Forcing student.

The generator is distilled against a frozen Wan2.2-S2V-14B teacher while three
latent-factor-proxy arms supply the quality signals DMD alone does not:
lip sync, identity preservation and texture sharpness. Each arm is folded into
the generator step with a small weight (--lam-sync / --lam-id / --lam-tex)
once training passes --arms-start.

Arm references are per-condition (matched GT): every hinge is measured against
the statistics of the sample's own source clip, not a global bank, so the
reference always carries this sample's conditioning.

Gradient path (three passes over the same RNG stream):

  pass 1  no-grad rollout for the teacher/student fake-score split.
  pass 2  grad rollout, then a differentiable full-sequence Wan VAE decode of
          the committed latents on the arm device; the arm losses produce a
          latent cotangent d(loss)/dz. TAE is deliberately not used here --
          its grid artefacts leaked through the gradient path in early runs.
  pass 3  the same rollout replayed with identical RNG; at each commit we
          immediately backward the arm cotangent. Replay reproduces the pass-2
          values bit-for-bit, so the cotangent applies at exactly the point it
          was computed at, and the immediate per-commit backward preserves the
          mutable-KV-cache / gradient-checkpointing invariant.

Arm losses (generated side, differentiable, centre-40% crop for all three):
  sync  SyncNet-v2 embedding distance curve on 5-frame mouth windows;
        one-sided hinge against the GT segment's own confidence.
  id    InceptionResnetV1(vggface2) cosine to the segment's ref.jpg embedding;
        one-sided hinge against the GT value.
  tex   Laplacian variance of the grayscale crop; one-sided hinge against GT.

Reference statistics come from a per-segment cache under FF_REF_CACHE, computed
once from the training manifest.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import paths
from utils import logging as _log


def _init_logger(experiment_name, config):
    """Rank-0 experiment tracking; a no-op when logging is disabled."""
    return _log.init(experiment_name, config)
from trainer.dmd_rollout import _roll_windows, rollout_dmd_backward, rollout_grad_windows
from utils.pairs_dataset import N_FRAMES, PAIRS, PairsDataset
from utils.cond_dataset import CondDataset
from model.student import build_student, set_phase
from utils.teacher_score import TeacherScore

PROMPT = paths.PROMPT
OUT = os.path.join(paths.OUTPUT_DIR, "dmd")
T_MIN, T_MAX, SHIFT = 20.0, 980.0, 5.0
EMA_DECAY, EMA_START = 0.99, 200

# ---- arm stack constants ----
REF_CACHE_DIR = paths.REF_CACHE
PREVIEW_DIR = os.path.join(paths.EVAL_ROOT, "preview")
# ---- periodic eval hook (after each --ckpt-iters save, rank 0) ----
EVAL_COND_DIR = os.path.join(paths.CACHE_DIR, "eval_cond")   # ref.jpg + audio.wav
EVAL_N_BLOCKS = 10        # 40 latents ~= 10s @16fps (157 px frames)
EVAL_GT_T0, EVAL_GT_DUR = 189.5, 10.0
EVAL_MAX_FID_FRAMES = 80  # eval_af's --max-fid-frames convention
# Anchor values for the pinned lecture condition (reference levels):
#   GT:         csim 0.771 sync_conf 6.46 sync_dist 8.54 fid 6.49  fvd_r3d 0.206 deltae 2.90 lpips 0.091
#   S2V-14B:    csim 0.564 sync_conf 4.23 sync_dist 10.88 fid 84.8 fvd 71.6      deltae 1.65 lpips 0.085
#   AF official: csim 0.707 sync_conf 4.77 sync_dist 10.76 fid 67.7 fvd 56.7      deltae 2.88 lpips 0.069
FPS = 16
VSHIFT = 15
_LAP = torch.tensor([[0.0, 1.0, 0.0],
                     [1.0, -4.0, 1.0],
                     [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


# ==========================================================================
# GT reference cache (lazy, per segment)
# ==========================================================================
_MANIFEST = None


def _manifest():
    global _MANIFEST
    if _MANIFEST is None:
        with open(os.path.join(PAIRS, "manifest.csv")) as f:
            _MANIFEST = {int(r["seg_id"]): r for r in csv.DictReader(f)}
    return _MANIFEST


def _center40(x):
    """Center 40% box crop (differentiable slice). [..., H, W] -> [..., h, w]."""
    H, W = x.shape[-2:]
    h, w = int(H * 0.4), int(W * 0.4)
    h0, w0 = (H - h) // 2, (W - w) // 2
    return x[..., h0:h0 + h, w0:w0 + w]


def _frames_480x832(frames):
    """GT clip frames (T,H,W,3 uint8) -> [T,3,480,832] float in [0,1],
    same Resize(480)+CenterCrop(480,832) convention as PairsDataset."""
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize(480),
        transforms.CenterCrop((480, 832)), transforms.ToTensor()])
    return torch.stack([tf(f) for f in frames])


def _lapvar(crop):
    """Laplacian variance on grayscale crops. crop [T,3,h,w] in [0,1] -> scalar."""
    w = torch.tensor([0.299, 0.587, 0.114], device=crop.device,
                     dtype=crop.dtype).view(1, 3, 1, 1)
    gray = (crop * w).sum(1, keepdim=True)
    lap = F.conv2d(gray, _LAP.to(device=crop.device, dtype=crop.dtype))
    return lap.flatten(1).var(dim=1, unbiased=False).mean()


_FACENET = None


def get_facenet(device):
    global _FACENET
    if _FACENET is None:
        try:  # eval_af's workaround: python ssl misses system CA certs
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
        except ImportError:
            pass
        from facenet_pytorch import InceptionResnetV1
        _FACENET = (InceptionResnetV1(pretrained="vggface2")
                    .eval().requires_grad_(False).to(device))
        print(f"[arms] InceptionResnetV1(vggface2) ready on {device}", flush=True)
    p = next(_FACENET.parameters())
    if p.device != torch.device(device):
        _FACENET.to(device)
    return _FACENET


def facenet_emb(net, crop):
    """crop [N,3,h,w] in [0,1] -> L2-normalized [N,512] (differentiable).

    32-frame checkpointed chunks: facenet activations for ~80 frames would
    otherwise add several GB to the arm backward peak.
    """
    x = F.interpolate(crop, size=(160, 160), mode="bilinear", align_corners=False)
    x = (x * 255.0 - 127.5) / 128.0
    outs = []
    for i0 in range(0, x.shape[0], 32):
        part = x[i0:i0 + 32]
        if torch.is_grad_enabled() and part.requires_grad:
            y = torch.utils.checkpoint.checkpoint(net, part, use_reentrant=False)
        else:
            y = net(part)
        outs.append(y)
    return F.normalize(torch.cat(outs, 0), dim=-1)


def _mfcc_tensor(audio_f32):
    """Segment audio -> [1,1,13,Tm] torch MFCC (eval_af int16 convention)."""
    from evaluation import metrics as eval_af
    a16 = np.round(np.clip(audio_f32, -1.0, 1.0) * 32767.0)
    m = eval_af.mfcc_psf(a16, 16000)
    return torch.from_numpy(m.T).float().view(1, 1, 13, -1)


def get_syncnet(device):
    """eval_af's SyncNet v2 loader; re-homed to `device` if the singleton moved."""
    from evaluation import metrics as eval_af
    m = eval_af.get_syncnet(device)
    if next(m.parameters()).device != torch.device(device):
        m.to(device)
        m.eval()
    return m


def compute_ref_stats(source, t0, dur, wav, device="cpu", sync_box=None):
    """GT reference stats for one clip window (source video + audio file).

    sync_box: optional (x0,x1,y0,y1) mouth box in 480x832 coords, forwarded
    to sync_conf_diff for the arm-convention conf (None = center-40% box,
    the non-discriminative legacy convention)."""
    from evaluation import metrics as eval_af
    track = eval_af.FaceTrack(source, t0=t0, dur=dur)
    audio = eval_af.load_audio_16k(wav)
    notes = []
    sync_conf, sync_dist, av_off = eval_af.metric_sync(
        track, audio, VSHIFT, device, notes)
    # ArcFace csim: GT frame 0 vs its own subsequent frames
    infos = track.analyze()
    embs = [i["emb"] for i in infos]
    e0 = next((e for e in embs if e is not None), None)
    csim_vals = [float(np.dot(e0, e)) for e in embs[1:] if e is not None] \
        if e0 is not None else []
    # facenet csim + lapvar + arm-convention sync conf on the pairs transform
    X = _frames_480x832(track.frames)
    crop = _center40(X)
    tex = float(_lapvar(crop).item())
    net = get_facenet(device)
    with torch.no_grad():
        emb = facenet_emb(net, crop.to(device)).cpu()
    cs_f = (emb[1:] * emb[0:1]).sum(-1)
    # sync_conf_arm: the GT's own conf measured in the ARM's differentiable
    # convention (center-40% crops on 480x832 frames at 16fps). The hinge
    # must compare like with like — the eval-convention conf (SCRFD mouth
    # crops, full-res) reads ~5-8 where the arm convention reads ~0.5-1 on
    # the SAME content (measured), so hinging against sync_conf would leave
    # the arm permanently saturated.
    # resample the GT window to 16fps with the same round-index convention
    # sync_conf_diff uses internally (25fps->16fps here)
    n16 = int(round(track.n * FPS / track.fps))
    idx16 = np.minimum(np.round(np.arange(n16) * track.fps / FPS).astype(int),
                       track.n - 1)
    mfcc_t = _mfcc_tensor(audio).to(device)
    with torch.no_grad():
        conf_arm = float(sync_conf_diff(
            get_syncnet(device), X[idx16][:N_FRAMES].to(device), mfcc_t,
            box=sync_box).item())
    return {
        "version": 2,
        "sync_conf": None if sync_conf is None else float(sync_conf),
        "sync_conf_arm": conf_arm,
        "sync_dist": None if sync_dist is None else float(sync_dist),
        "av_offset": None if av_off is None else int(av_off),
        "csim": float(np.mean(csim_vals)) if csim_vals else None,
        "csim_facenet": float(cs_f.mean().item()),
        "tex_lapvar": tex,
        "n_frames": int(track.n),
        "notes": notes,
    }


def build_ref_stats(seg_id, device="cpu"):
    """Compute the GT reference stats for one segment from its source clip."""
    row = _manifest()[seg_id]
    t0, t1 = float(row["t0"]), float(row["t1"])
    wav = os.path.join(PAIRS, "media", f"seg_{seg_id:05d}", "audio.wav")
    stats = compute_ref_stats(row["source"], t0, t1 - t0, wav, device)
    stats.update({"seg_id": seg_id, "source": row["source"], "t0": t0})
    return stats


def get_ref_stats(seg_id, device="cpu"):
    """Lazy per-segment reference cache (atomic write; one builder wins)."""
    os.makedirs(REF_CACHE_DIR, exist_ok=True)
    path = os.path.join(REF_CACHE_DIR, f"{seg_id:05d}.json")
    if os.path.exists(path):
        with open(path) as f:
            stats = json.load(f)
        if stats.get("version") == 2:
            return stats
    stats = build_ref_stats(seg_id, device=device)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(stats, f, indent=1)
    os.replace(tmp, path)
    print(f"[arms] ref cache built seg {seg_id}: sync_conf "
          f"{stats['sync_conf']:.3f} (arm {stats['sync_conf_arm']:.3f}) "
          f"csim {stats['csim']:.3f} "
          f"csim_facenet {stats['csim_facenet']:.3f} "
          f"tex {stats['tex_lapvar']:.4f}", flush=True)
    return stats


_GLOBAL_STATS = None
GLOBAL_STATS_PATH = os.path.join(REF_CACHE_DIR, "_global_cond.json")


def _global_cond_stats():
    """Dataset-level GT floors for cond segments (no per-seg source video).

    Medians over a sample of pairs_single_all segments measured in the exact
    arm conventions (measured once on the training set). The arms are one-sided
    hinges (floors, not targets), so a dataset-level level is the right
    granularity for segments whose GT clip is not on disk (AVSpeech cond
    dirs) — and a per-segment lazy FaceTrack build for 43.5k segments would
    stall training for hours.
    """
    global _GLOBAL_STATS
    if _GLOBAL_STATS is None:
        with open(GLOBAL_STATS_PATH) as f:
            _GLOBAL_STATS = json.load(f)
    return _GLOBAL_STATS


_MBOXES = None


def _mbox_store():
    """seg_dir -> mouth box map, disk-backed (ref_cache/_mouth_boxes_r*.jsonl).

    Lazy per-segment SCRFD mouth-box detection: each rank appends its own
    detections to its own file (no write races); the merged view loads once —
    a rank only ever reads back its OWN segments in later epochs, which are
    in its own file.
    """
    global _MBOXES
    if _MBOXES is None:
        import glob
        _MBOXES = {}
        for p in glob.glob(os.path.join(REF_CACHE_DIR,
                                        "_mouth_boxes_r*.jsonl")):
            for l in open(p):
                try:
                    r = json.loads(l)
                    _MBOXES[r["seg_dir"]] = r["box"]
                except Exception:
                    pass
    return _MBOXES


def seg_mouth_box(seg_dir, app=None):
    """Mouth box (x0,x1,y0,y1) for a cond seg_dir: cached hit, else lazy
    SCRFD detection on ref.jpg (480x832 transform, SyncNet crop convention,
    same SyncNet crop convention), appended to this rank's
    jsonl. None on detection failure (caller falls back to the global
    median box). ~1s CPU on first visit of a segment, free afterwards."""
    store = _mbox_store()
    if seg_dir in store:
        return store[seg_dir]
    box = None
    try:
        import numpy as np
        from evaluation import metrics as eval_af
        from PIL import Image
        from torchvision import transforms
        img = Image.open(os.path.join(seg_dir, "ref.jpg")).convert("RGB")
        img = transforms.Compose([
            transforms.Resize(480), transforms.CenterCrop((480, 832))])(img)
        arr = np.array(img)[:, :, ::-1].copy()           # RGB -> BGR
        face_app = app if app is not None else eval_af.get_face_app()
        faces = face_app.get(arr)
        if faces:
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                  * (f.bbox[3] - f.bbox[1]))
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            s = max(x2 - x1, y2 - y1) / 2
            box = [int(max(0, cx - 1.4 * s)), int(min(832, cx + 1.4 * s)),
                   int(max(0, cy - s)), int(min(480, cy + 1.8 * s))]
    except Exception as e:
        print(f"[arms] mouth box detect failed for {seg_dir}: {e}",
              flush=True)
    store[seg_dir] = box
    rank = os.environ.get("LOCAL_RANK", "0")
    with open(os.path.join(REF_CACHE_DIR, f"_mouth_boxes_r{rank}.jsonl"),
              "a") as f:
        f.write(json.dumps({"seg_dir": seg_dir, "box": box}) + "\n")
    return box


# ==========================================================================
# Differentiable decode + arm losses (EF plumbing)
# ==========================================================================
def wan_decode_grad(vae, z, dec_dtype):
    """Gradient-carrying Wan VAE decode: z [1,F,16,60,104] -> [T,3,H,W] [0,1].

    TAE is banned from training (its grid artifacts bled through the
    gradient path into the student latents — the 2026-10-21 mesh-on-face
    finding). This is the real decoder, deployment-consistent. Full-sequence
    decode with grad: the autograd transient is large, watch memory if F
    grows (the folded-target warmup arm in warmup_arms.py is the zero-
    decoder-grad alternative).
    """
    px = vae.decode_to_pixel(z.to(dec_dtype), use_cache=True)[0]
    return ((px.clamp(-1, 1) + 1) / 2).float()




def sync_conf_diff(syncnet, frames, mfcc_t, vshift=VSHIFT, box=None):
    """Differentiable SyncNet conf on decoded frames.

    frames: [T,3,H,W] in [0,1] (RGB, 16fps). mfcc_t: [1,1,13,Tm] (no grad,
    eval_af.mfcc_psf of the int16-domain segment audio). Mirrors
    eval_af.metric_sync exactly except the mouth crop, which is
    differentiable: `box` (x0,x1,y0,y1) — the SyncNet-convention mouth box
    (cols [cx-1.4s, cx+1.4s] x rows [cy-s, cy+1.8s]) measured on the
    segment's ref.jpg and held FIXED over the window (per-segment constant,
    so the slice stays differentiable). Default None = the old center-40%
    box, which reads ~0.5-1 on GT and ~1.7 on unsynced gen alike (mouth is
    ~13% of the box area — signal drowned by eye/head motion) and cannot
    discriminate; the mouth box concentrates it.
    25fps index resample, 5-frame windows, BGR x255,
    forward_lip/forward_aud, pairwise L2, mean over windows per offset,
    conf = median(mdist) - min(mdist). The lip CNN runs in 32-window
    checkpointed chunks: its conv3d activations (~10GB at 115 windows) would
    otherwise dominate the arm backward peak.
    """
    T = frames.shape[0]
    if box is not None:
        x0, x1, y0, y1 = box
        crop = frames[..., y0:y1, x0:x1]
    else:
        crop = _center40(frames)
    im = F.interpolate(crop, size=(224, 224), mode="bilinear",
                       align_corners=False) * 255.0
    im = im.flip(1)                                   # RGB -> BGR
    n25 = int(round(T * 25.0 / FPS))
    idx25 = torch.clamp(
        torch.round(torch.arange(n25, device=frames.device) * FPS / 25.0)
        .long(), max=T - 1)
    tm = mfcc_t.shape[-1]
    lastframe = min(n25, (tm - 20) // 4 + 1) - 5
    im25 = im[idx25]                                  # [n25,3,224,224]
    imw = im25.unfold(0, 5, 1)[:lastframe].permute(0, 1, 4, 2, 3).contiguous()
    feats = []
    for i0 in range(0, lastframe, 32):
        part = imw[i0:i0 + 32]
        if torch.is_grad_enabled() and part.requires_grad:
            f = torch.utils.checkpoint.checkpoint(
                syncnet.forward_lip, part, use_reentrant=False)
        else:
            f = syncnet.forward_lip(part)
        feats.append(f)
    im_feat = torch.cat(feats, 0)                     # [last,1024]
    cc = mfcc_t[0, 0].unfold(1, 20, 4)[:, :lastframe]        # [13,last,20]
    cc = cc.permute(1, 0, 2).unsqueeze(1).contiguous()       # [last,1,13,20]
    cc_feat = syncnet.forward_aud(cc)                 # [last,1024]
    cc_pad = F.pad(cc_feat, (0, 0, vshift, vshift))
    win = 2 * vshift + 1
    dists = torch.stack([
        torch.linalg.vector_norm(
            im_feat - cc_pad[j:j + lastframe], dim=-1)
        for j in range(win)])                         # [win,last]
    mdist = dists.mean(dim=1)                         # [win]
    return torch.median(mdist) - mdist.min()


class ArmStack:
    """Arm models + per-segment caches (mfcc, ref.jpg embedding, ref stats).

    arm_device: where the differentiable decode + frozen arm networks live.
    EF's enc_device pattern (train_ef_dist.py): the decode+VJP transient
    (~30G fp32 at 480x832, measured) and the rollout graph never share a
    card; autograd carries gradients across devices transparently. Default
    (None) = same device as training.
    """

    def __init__(self, device, lam_sync, lam_id, lam_tex, arm_device=None,
                 bf16=True, vae=None):
        self.device = device
        self.arm_device = torch.device(arm_device) if arm_device else device
        self.lams = (lam_sync, lam_id, lam_tex)
        self.bf16 = bf16
        self._mfcc = {}
        self._refemb = {}
        self._refs = {}
        # decoder: the REAL Wan VAE — REQUIRED (TAE is banned from training,
        # its grid artifacts bled into the student, 2026-10-21)
        if vae is None:
            raise ValueError("ArmStack requires the Wan VAE (vae=...); "
                             "TAE decode is banned from training")
        self.vae = vae
        self._dec_dtype = next(vae.model.parameters()).dtype
        self.syncnet = get_syncnet(self.arm_device)
        self.facenet = get_facenet(self.arm_device)

    def refs(self, seg):
        # seg: int (pairs_1k manifest row, per-seg GT stats) or str (cond
        # seg_dir, dataset-level floors — no per-seg source video on disk)
        if seg not in self._refs:
            self._refs[seg] = (get_ref_stats(seg, device=self.arm_device)
                               if isinstance(seg, int)
                               else _global_cond_stats())
        return self._refs[seg]

    def mfcc(self, seg):
        if seg not in self._mfcc:
            from evaluation import metrics as eval_af
            wav = (os.path.join(PAIRS, "media", f"seg_{seg:05d}", "audio.wav")
                   if isinstance(seg, int) else os.path.join(seg, "audio.wav"))
            self._mfcc[seg] = _mfcc_tensor(
                eval_af.load_audio_16k(wav)).to(self.arm_device)
        return self._mfcc[seg]

    def ref_emb(self, seg):
        if seg not in self._refemb:
            from PIL import Image
            from torchvision import transforms
            jpg = (os.path.join(PAIRS, "media", f"seg_{seg:05d}", "ref.jpg")
                   if isinstance(seg, int) else os.path.join(seg, "ref.jpg"))
            img = Image.open(jpg).convert("RGB")
            x = transforms.ToTensor()(transforms.CenterCrop((480, 832))(
                transforms.Resize(480)(img))).unsqueeze(0).to(self.arm_device)
            with torch.no_grad():
                self._refemb[seg] = facenet_emb(
                    self.facenet, _center40(x))[0]
        return self._refemb[seg]

    def mouth_box(self, seg, refs):
        # cond segs (str): per-segment ref.jpg box, lazy disk-cached, falling
        # back to the global median box; pairs segs (int): whatever the ref
        # cache carries (may be None -> center-40% legacy box)
        if isinstance(seg, str):
            box = seg_mouth_box(seg)
            if box:
                return box
        return refs.get("mouth_box")

    def losses(self, z_leaf, seg_ids, px_list=None):
        """Arm losses for one batch. z_leaf [B,F,16,60,104] fp32 with grad,
        already on self.arm_device (caller moves it; the cotangent is moved
        back by the caller as well).

        px_list: optional precomputed decodes (one [T,3,H,W] per segment) —
        lets the lip-discriminator share the same decode instead of paying
        a second VAE pass.

        Returns (total, parts): total = sum of lam-weighted hinges (grad);
        parts = float dict of raw hinges + gen stat levels for logging.
        """
        lam_sync, lam_id, lam_tex = self.lams
        # the eval_af syncnet singleton may have been re-homed by the eval
        # hook since the last arm call — get_syncnet moves it back if so
        self.syncnet = get_syncnet(self.arm_device)
        # drop cached-but-unoccupied blocks (rollout graphs etc.) before the
        # decode+VJP transient; only unoccupied memory is released
        torch.cuda.empty_cache()
        total = z_leaf.new_zeros(())
        acc = {"arm_sync": 0.0, "arm_id": 0.0, "arm_tex": 0.0,
               "arm_sync_conf": 0.0, "arm_csim": 0.0, "arm_lapvar": 0.0}
        for b, seg in enumerate(seg_ids):
            # bf16 autocast: ~halves the decode transient and ~2x faster
            # decode. The cotangent is a gradient signal (leaf stays fp32);
            # bf16 relative error ~4e-3 is irrelevant to one-sided hinges.
            with torch.autocast("cuda", torch.bfloat16, enabled=self.bf16):
                refs = self.refs(seg)
                if px_list is not None:
                    px = px_list[b]                    # shared decode
                else:
                    px = wan_decode_grad(self.vae, z_leaf[b:b + 1],
                                         self._dec_dtype)   # [T,3,H,W]
                crop = _center40(px)
                # sync arm: hinge against the GT level measured in the SAME
                # (arm) convention — per-segment ref.jpg mouth box when
                # available (ArmStack.mouth_box), else the refs/global box,
                # else the non-discriminative center-40% legacy box
                conf = sync_conf_diff(self.syncnet, px, self.mfcc(seg),
                                      box=self.mouth_box(seg, refs))
                l_sync = torch.relu(
                    torch.tensor(float(refs["sync_conf_arm"]), device=px.device)
                    - conf)
                # identity arm
                emb = facenet_emb(self.facenet, crop)                # [T,512]
                gen_csim = (emb * self.ref_emb(seg).unsqueeze(0)).sum(-1).mean()
                l_id = torch.relu(
                    torch.tensor(float(refs["csim_facenet"]), device=px.device)
                    - gen_csim)
                # texture arm
                gen_lapvar = _lapvar(crop)
                l_tex = torch.relu(
                    torch.tensor(float(refs["tex_lapvar"]), device=px.device)
                    - gen_lapvar)
            total = total + (lam_sync * l_sync + lam_id * l_id
                             + lam_tex * l_tex).float()
            acc["arm_sync"] += float(l_sync.item())
            acc["arm_id"] += float(l_id.item())
            acc["arm_tex"] += float(l_tex.item())
            acc["arm_sync_conf"] += float(conf.item())
            acc["arm_csim"] += float(gen_csim.item())
            acc["arm_lapvar"] += float(gen_lapvar.item())
        n = max(len(seg_ids), 1)
        for k in acc:
            acc[k] /= n
        return total, acc


def rollout_cot_backward(pipe, noise, conditional_dict, n_blocks,
                         initial_latent, cot, loss_scale=1.0):
    """Arm cotangent replay (EF replay discipline, per-commit variant).

    Replays the SAME RNG as the pass-1/pass-2 rollouts (caller restores the
    snapshot), so each committed block reproduces the values the cotangents
    were computed at; immediately backprops loss_scale * <cot_f, pred_f>
    through its committing window before the KV cache mutates — the same
    invariant as rollout_dmd_backward.
    """
    nfpb = pipe.num_frame_per_block
    cot = cot.detach()

    def on_commit(f, pred_f):
        c_f = cot[:, f * nfpb:(f + 1) * nfpb]
        loss_f = (pred_f.float() * c_f).sum() * loss_scale
        loss_f.backward()

    _roll_windows(pipe, noise, conditional_dict, n_blocks,
                  initial_latent=initial_latent, on_commit=on_commit)


# ==========================================================================
# Condition batches from raw media (pinned preview / eval hook)
# ==========================================================================
def build_cond_batch(ds, device, media_dir, n_px_frames):
    """PairsDataset-shaped batch from ref.jpg + audio.wav (same assembly as
    PairsDataset.__getitem__: ref VAE latent, (n_px+1)-token audio_emb, y
    over 1 + n_px/4 latent frames)."""
    from PIL import Image
    ds._lazy()
    img = Image.open(os.path.join(media_dir, "ref.jpg")).convert("RGB")
    pv = ds.totensor(ds.crop(ds.resize(img)))
    pv = (pv.unsqueeze(1).unsqueeze(0) * 2 - 1.0)
    ref = ds._vae.encode_to_latent(pv.to(device))[0, 0].to(torch.bfloat16)
    audio_emb = ds._audio(os.path.join(media_dir, "audio.wav"),
                          n_px_frames).to(device)
    f_lat = 1 + n_px_frames // 4
    y_img = ref.unsqueeze(1).repeat(1, f_lat, 1, 1)
    msk = torch.ones(1, f_lat, 60, 104, device=device)
    msk[:, 0] = 0.0
    y = torch.cat([y_img, msk], dim=0)
    return {"noisy": ref[None, None],                      # [1,1,16,60,104]
            "audio_emb": audio_emb[None].to(torch.bfloat16),
            "y": y[None].to(torch.bfloat16)}


def build_fixed_preview(ds, device):
    """Pinned preview sample: eval_set/short/id_000003 (clean lecture segment,
    80 px frames)."""
    return build_cond_batch(ds, device, PREVIEW_DIR, N_FRAMES)


# ==========================================================================
# Periodic eval hook: 10s preview + full AF eval suite after each ckpt save
# ==========================================================================
@torch.no_grad()
def _eval_hook(pipe, ds, pemb, device, it):
    """Generate a ~10s preview on the pinned lecture condition with the
    CURRENT generator weights and run eval_af's metric suite on it.

    Rank-0 only, inside the training loop (same pattern as _preview:
    broadcast_buffers=False DDP, so these forwards hit no collective; other
    ranks proceed to their next collective). Metric models lazy-load on
    first call. Never raises into the training loop.
    """
    t_start = time.time()
    try:
        from evaluation import metrics as eval_af
        from torchvision.io import write_video
        fb = build_cond_batch(ds, device, EVAL_COND_DIR,
                              EVAL_N_BLOCKS * 4 * 4)      # 160 px frames
        pipe.kv_cache_clean = None                        # batch-1 caches
        fcond = {"prompt_embeds": pemb.expand(1, -1, -1),
                 "audio_emb": fb["audio_emb"], "y": fb["y"]}
        g = torch.Generator(device=device).manual_seed(1234)  # fixed seed: comparable across ckpts
        noise = torch.randn(1, EVAL_N_BLOCKS * 4, 16, 60, 104, generator=g,
                            device=device, dtype=torch.bfloat16)
        committed = rollout_grad_windows(pipe, noise, fcond, EVAL_N_BLOCKS,
                                         initial_latent=fb["noisy"][:, :1])
        x = torch.cat([fb["noisy"][:, :1]] + [c.detach() for c in committed], dim=1)
        del committed
        pv = pipe.vae.decode_to_pixel(x[:1], use_cache=False)[0]   # [F,3,H,W]
        expected_frames = 4 * (x.shape[1] - 1) + 1
        if pv.shape[0] != expected_frames:
            raise RuntimeError(
                f"expected {expected_frames} decoded frames, got {pv.shape[0]}")
        comb = ((pv.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).cpu()
        del x, pv
        pipe.kv_cache_clean = None                        # rebuild at train batch
        os.makedirs(f"{OUT}/preview_eval", exist_ok=True)
        path = f"{OUT}/preview_eval/step_{it:06d}.mp4"
        write_video(path, comb.permute(0, 2, 3, 1), fps=16)
        del comb, fb, fcond, noise
        torch.cuda.empty_cache()

        # ---- eval_af suite (module import; models lazy-load) ----
        notes = []
        gen = eval_af.FaceTrack(path)                     # full 257-frame track
        ref_bgr = eval_af.load_ref_bgr(
            os.path.join(EVAL_COND_DIR, "ref.jpg"))
        audio = eval_af.load_audio_16k(
            os.path.join(EVAL_COND_DIR, "audio.wav"))
        clip = None
        with open(os.path.join(EVAL_COND_DIR, "src.txt")) as f:
            for line in f:
                if line.startswith("CLIP_PATH="):
                    clip = line.strip().split("=", 1)[1]
        gt = eval_af.FaceTrack(clip, t0=EVAL_GT_T0, dur=EVAL_GT_DUR,
                               cap=EVAL_MAX_FID_FRAMES)
        gen_capped = eval_af.FaceTrack(path, cap=EVAL_MAX_FID_FRAMES) \
            if gen.n > EVAL_MAX_FID_FRAMES else gen
        dev = str(device)
        # the ArmStack re-homes eval_af's syncnet singleton to its arm_device
        # (ring card); move it back before metric_sync or the conv hits a
        # cross-device weight/input mismatch (smoke_cond2, it-2)
        get_syncnet(dev)
        metrics = {}
        metrics["csim"] = eval_af.metric_csim(gen, ref_bgr, notes)
        c, d, o = eval_af.metric_sync(gen, audio, VSHIFT, dev, notes)
        metrics["sync_conf"], metrics["sync_dist"], metrics["av_offset"] = c, d, o
        metrics["fid"] = eval_af.metric_fid(gen_capped, gt, dev, notes)
        metrics["fvd_r3d"] = eval_af.metric_fvd(gen_capped, gt, dev, notes)
        de, _slope = eval_af.metric_deltae(gen, notes)
        metrics["deltae_mean"] = de
        metrics["adj_lpips"] = eval_af.metric_adj_lpips(gen, dev, notes)
        metrics = {k: (None if v is None else round(float(v), 4))
                   for k, v in metrics.items()}
        dt = time.time() - t_start
        print(f"[eval] step {it}: "
              + " ".join(f"{k}={v}" for k, v in metrics.items())
              + f" ({dt:.0f}s, video {path})", flush=True)
        if swan is not None:
            swan.log({k: v for k, v in metrics.items() if v is not None},
                     step=it)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"eval hook failed at step {it}: {e}", flush=True)


# ==========================================================================
# Trainer (DMD + quality arms)
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--gen-lr", type=float, default=1.5e-6)
    ap.add_argument("--critic-lr", type=float, default=4e-7)
    ap.add_argument("--critic-ratio", type=int, default=5)
    ap.add_argument("--critic-warmup", type=int, default=100)
    ap.add_argument("--preview-iters", type=int, default=100)
    ap.add_argument("--ckpt-iters", type=int, default=500)
    ap.add_argument("--log-iters", type=int, default=1)
    ap.add_argument("--n-blocks", type=int, default=5)
    ap.add_argument("--resume", default="")
    ap.add_argument("--latents-dir", default="latents_single")
    ap.add_argument("--cond-manifest", default="")
    ap.add_argument("--out", default=os.path.join(paths.OUTPUT_DIR, "dmd"),
                    help="checkpoint/preview output dir (module-level OUT)")
    ap.add_argument("--swan-name", default="dmd_arms_v1")
    ap.add_argument("--teacher-offload", action="store_true",
                    help="stream teacher DiT blocks CPU->GPU (tight-memory mode)")
    # ---- arms ----
    ap.add_argument("--arms-start", type=int, default=300,
                    help="arms activate on gen iterations after this iter")
    ap.add_argument("--lam-sync", type=float, default=0.1)
    ap.add_argument("--lam-id", type=float, default=0.05)
    ap.add_argument("--lam-tex", type=float, default=0.05)
    ap.add_argument("--arms-device", default="",
                    help="device for the differentiable decode + frozen arm "
                         "networks. 'same' = the training card (recommended "
                         "with teacher-move: 44G training + ~17G arm "
                         "transient, single-process accounting). '' = EF "
                         "enc_device ring to the next card (legacy).")
    ap.add_argument("--arms-bf16", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="bf16 autocast for the arm decode+scoring "
                         "(~10G transient vs ~40G fp32, ~2x faster decode). "
                         "Cotangent stays fp32 (leaf dtype); hinge arms are "
                         "insensitive to bf16 noise.")
    args = ap.parse_args()
    global OUT
    OUT = args.out
    assert args.n_blocks * 4 <= 20, "pairs provide 20 non-ref latent frames"
    nF = args.n_blocks * 4

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    torch.manual_seed(42 + rank)

    # ---- generator (Phase B: adaptor + LoRA) ----
    pipe = build_student(device)
    set_phase(pipe, "B")
    # fixed prompt embedding from the pipeline's own T5 (already bf16 on GPU),
    # then free it (~11G) BEFORE building the critic — two resident T5s would
    # not fit; the DMD loop never calls _build_conditionals (cond dicts in).
    with torch.no_grad():
        out = pipe.text_encoder([PROMPT])["prompt_embeds"]
        pemb = out[0] if isinstance(out, list) else out
        pemb = pemb.to(device=device, dtype=torch.bfloat16)
        if pemb.dim() == 2:
            pemb = pemb.unsqueeze(0)
    del pipe.text_encoder
    torch.cuda.empty_cache()
    # ---- critic (fake score): same init, ALL params trainable ----
    critic_pipe = build_student(device)
    critic_pipe.generator.model.requires_grad_(True)
    del critic_pipe.text_encoder, critic_pipe.vae
    torch.cuda.empty_cache()
    if args.resume:
        sd = torch.load(args.resume, map_location="cpu")
        gsd = sd.get("generator", sd)
        for p in (pipe, critic_pipe):
            if "adaptor" in gsd:
                p.generator.model.audio_adaptor.load_state_dict(gsd["adaptor"])
            if "lora" in gsd:
                p.generator.model.load_state_dict(gsd["lora"], strict=False)
        if "critic" in sd:
            critic_pipe.generator.model.load_state_dict(sd["critic"])
        print(f"[r{rank}] resumed from {args.resume}")
    start_iter = int(sd.get("iter", 0)) if args.resume and isinstance(sd, dict) else 0

    gen_model = pipe.generator.model
    gen_model.gradient_checkpointing = True
    gen_model.train()
    # broadcast_buffers=False: buffers (rope freqs) are identical across ranks,
    # and rank-0-only preview forwards must not hit a collective.
    pipe.generator = DDP(pipe.generator, device_ids=[local],
                         find_unused_parameters=True, broadcast_buffers=False)
    critic_model = critic_pipe.generator.model
    critic_model.gradient_checkpointing = True
    critic_model.train()
    critic_pipe.generator = DDP(critic_pipe.generator, device_ids=[local],
                                find_unused_parameters=True, broadcast_buffers=False)

    gen_params = [p for p in gen_model.parameters() if p.requires_grad]
    critic_params = [p for p in critic_model.parameters() if p.requires_grad]
    gen_opt = torch.optim.AdamW(gen_params, lr=args.gen_lr, betas=(0.0, 0.999),
                                weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critic_params, lr=args.critic_lr,
                                   betas=(0.0, 0.999), weight_decay=0.01)
    gen_opt.zero_grad(set_to_none=True)
    critic_opt.zero_grad(set_to_none=True)
    ema = EMA(gen_model, EMA_DECAY)
    if args.resume and isinstance(sd, dict) and sd.get("ema"):
        for k, v in sd["ema"].items():
            if k in ema.shadow:
                ema.shadow[k].copy_(v)

    # ---- teacher (real score, frozen) ----
    # two-wave teacher build to keep peak host memory bounded
    teacher = None
    for wave in range(2):
        if rank // 3 == wave:
            teacher = TeacherScore(device, offload_blocks=args.teacher_offload)
        dist.barrier()

    # ---- arms (every rank; refs are per-segment so ranks build disjoint
    # caches for their own sampler shards) ----
    arms = None
    if args.arms_start < args.steps:
        # --arms-device same: arm decode+scoring on the TRAINING card. Now
        # the default for the 20k run: with the teacher DiT moved out during
        # the arm phase the card holds post-pass-2 training (~44G) + the
        # bf16 arm transient (~17G, probe_arm_mem measured 61G peak) — fits
        # with ~34G headroom, all in ONE process (no cross-process cuDNN
        # contention, allocator sees the whole picture). The old EF ring
        # (next card) crashed repeatedly at 6 ranks: first the 44+21+28
        # overlap, then cuDNN_STATUS_EXECUTION_FAILED inside the decode.
        # EF's original enc_device rationale (a ~40G fp32 transient that
        # could not share a card with the rollout graph) no longer applies
        # under bf16 + teacher-move.
        if args.arms_device == "same":
            arm_dev = ""
        else:
            arm_dev = args.arms_device or (
                f"cuda:{(local + 1) % world}" if world > 1 else "")
        arms = ArmStack(device, args.lam_sync, args.lam_id, args.lam_tex,
                        arm_device=arm_dev or None, bf16=args.arms_bf16)

    ds = (CondDataset(device, args.cond_manifest) if args.cond_manifest
          else PairsDataset(device, latents_dir=args.latents_dir))
    fixed_batch = build_fixed_preview(ds, device) if rank == 0 else None
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True)
    dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=0,
                    drop_last=True)

    def cycle(loader, samp):
        while True:
            samp.set_epoch(samp.epoch if hasattr(samp, "epoch") else 0)
            for b in loader:
                yield b
            samp.epoch += 1

    global swan
    swan = _init_logger(args.swan_name, vars(args) | {"world": world})
    os.makedirs(OUT, exist_ok=True)

    sched = pipe.scheduler
    tgrid = sched.timesteps.to(device=device, dtype=torch.float32)

    def sample_t(bsz):
        t_raw = torch.rand(bsz, device=device) * (T_MAX - T_MIN) + T_MIN
        s = t_raw / 1000.0
        t_w = SHIFT * s / (1 + (SHIFT - 1) * s) * 1000.0       # shift-5 warp
        idx = torch.argmin((tgrid.unsqueeze(0) - t_w.unsqueeze(1)).abs(), dim=1)
        return tgrid[idx]                                        # snapped [B]

    it, ostep, gen_back, t0 = start_iter, 0, 0, time.time()
    acc = {"gen": 0.0, "critic": 0.0, "gnorm": 0.0, "cnorm": 0.0, "n_gen": 0,
           "arm_sync": 0.0, "arm_id": 0.0, "arm_tex": 0.0,
           "arm_sync_conf": 0.0, "arm_csim": 0.0, "arm_lapvar": 0.0,
           "n_arm": 0}
    it_stream = cycle(dl, sampler)
    while it < args.steps:
        for batch in it_stream:
            if it >= args.steps:
                break
            it += 1
            B = batch["noisy"].shape[0]
            cond_full = {"prompt_embeds": pemb.expand(B, -1, -1),
                         "audio_emb": batch["audio_emb"].squeeze(1),
                         "y": batch["y"].squeeze(1)}
            ref = batch["noisy"].squeeze(1)[:, :1]              # [B,1,16,60,104]

            noise = torch.randn(B, nF, 16, 60, 104,
                                device=device, dtype=torch.bfloat16)
            # pass 1 (no grad): committed clean latents, graph-free
            rng = torch.cuda.get_rng_state(device)
            with torch.no_grad():
                x0_fake = torch.cat(
                    rollout_grad_windows(pipe, noise, cond_full, args.n_blocks,
                                         initial_latent=ref),
                    dim=1)                                  # [B,nF,16,60,104]

            # shared (x_t, t) for fake/real scores
            t_snap = sample_t(B)                                # [B]
            t_bf = t_snap.unsqueeze(1).expand(B, nF).contiguous()
            eps = torch.randn_like(x0_fake)
            x_t = sched.add_noise(x0_fake.flatten(0, 1), eps.flatten(0, 1),
                                  t_snap.repeat_interleave(nF)).unflatten(0, (B, nF))
            # scored frames 1..nF: audio tokens [1, 4*nF-2) = 4*nF-3 tokens,
            # the adaptor rule 1+4*(F-1); also keeps the built-in AudioPack's
            # (T_a+3)%4==0 requirement of _forward_train (always prepends 3).
            cond_scored = {"prompt_embeds": cond_full["prompt_embeds"],
                           "audio_emb": cond_full["audio_emb"][:, 1:4 * nF - 2],
                           "y": cond_full["y"][:, :, 1:nF + 1]}

            do_gen = it > args.critic_warmup and it % args.critic_ratio == 0
            if do_gen:
                with torch.no_grad():
                    raw = batch["seg_id"]
                    if torch.is_tensor(raw):
                        # PairsDataset: int seg ids -> pairs_1k media dirs
                        segs = [int(s) for s in raw.view(-1)]
                        dirs = [os.path.join(PAIRS, "media", f"seg_{s:05d}")
                                for s in segs]
                    else:
                        # CondDataset: seg_dir strings (collated to a list);
                        # ref.jpg/audio.wav live right inside each dir
                        segs = [str(s) for s in raw]
                        dirs = segs
                    tconds = [teacher.prepare_condition(
                        s,
                        os.path.join(d, "ref.jpg"),
                        os.path.join(d, "audio.wav"))
                        for s, d in zip(segs, dirs)]
                    x0_real = teacher.pred_x0(x_t, t_snap, tconds)
                    _, pred_fake = critic_pipe.generator(x_t, cond_scored, t_bf)
                    normalizer = (x0_fake.float() - x0_real).abs().mean(
                        dim=[1, 2, 3, 4], keepdim=True)
                    grad = (pred_fake.float() - x0_real) / normalizer
                    grad = torch.nan_to_num(grad)
                # pass 2 (grad, identical RNG replay): immediate per-window
                # backward of 0.5*MSE(block, sg(x0_fake - grad)) / accum
                torch.cuda.set_rng_state(rng, device)
                committed, gen_loss_val = rollout_dmd_backward(
                    pipe, noise, cond_full, args.n_blocks, initial_latent=ref,
                    target=(x0_fake.float() - grad),
                    loss_scale=1.0 / (args.n_blocks * args.accum))
                del grad
                acc["gen"] += gen_loss_val * args.accum
                acc["n_gen"] += 1

                # ---- three-arm quality losses (EF cotangent replay) ----
                if arms is not None and it > args.arms_start:
                    # free the teacher DiT blocks (28G) for the arm transient:
                    # the teacher is only used in pred_x0 (above), never in
                    # the arms — yet at 72G live training footprint the
                    # neighbor's ~21G arm transient OOMed the shared card
                    # even with barriers/cache trims (crash at it ~315).
                    nm_blocks = teacher.model.noise_model.blocks
                    if not args.teacher_offload:
                        nm_blocks.to("cpu")
                    # rank alignment: the arm transient (~21G on the ring
                    # neighbor's card) must never overlap a training peak
                    dist.barrier()      # every rank's pass 2 done
                    torch.cuda.empty_cache()   # drop pass-2 + teacher residue
                    z = torch.cat(committed, dim=1)              # [B,nF,16,60,104]
                    del committed
                    z_leaf = z.detach().to(arms.arm_device).float() \
                        .requires_grad_(True)
                    arm_total, arm_log = arms.losses(z_leaf, segs)
                    (cot_z,) = torch.autograd.grad(arm_total, z_leaf)
                    cot_z = cot_z.to(device)
                    del z, z_leaf
                    # free the arm-device caching-allocator residue before
                    # pass 3 rebuilds the rollout graph
                    if arms.arm_device != device:
                        with torch.cuda.device(arms.arm_device):
                            torch.cuda.empty_cache()
                    dist.barrier()      # arm transients done everywhere
                    if not args.teacher_offload:
                        # teacher back ONLY after the barrier: restoring
                        # before it let a fast rank land 28G on a card where
                        # a slower neighbor's arm transient was still live
                        # (44+21+28=93G -> OOM at it ~340)
                        nm_blocks.to(device)
                    # pass 3 (grad, same RNG replay): per-commit cotangent
                    # backward, accumulating into the same gen opt step
                    torch.cuda.set_rng_state(rng, device)
                    rollout_cot_backward(
                        pipe, noise, cond_full, args.n_blocks,
                        initial_latent=ref, cot=cot_z,
                        loss_scale=1.0 / args.accum)
                    del cot_z
                    for k in ("arm_sync", "arm_id", "arm_tex",
                              "arm_sync_conf", "arm_csim", "arm_lapvar"):
                        acc[k] += arm_log[k]
                    acc["n_arm"] += 1

                gen_back += 1
                if gen_back % args.accum == 0:
                    acc["gnorm"] = torch.nn.utils.clip_grad_norm_(gen_params, 1.0).item()
                    gen_opt.step()
                    gen_opt.zero_grad(set_to_none=True)
                    ostep += 1
                    if ostep >= EMA_START:
                        ema.update(gen_model)

            # ---- critic update (score matching), every iteration ----
            _, pred_fake = critic_pipe.generator(x_t, cond_scored, t_bf)
            critic_loss = torch.nn.functional.mse_loss(
                pred_fake.float(), x0_fake.float())
            critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            acc["cnorm"] = torch.nn.utils.clip_grad_norm_(critic_params, 1.0).item()
            critic_opt.step()
            acc["critic"] += critic_loss.item()

            if rank == 0 and it % args.log_iters == 0:
                el = time.time() - t0
                n = args.log_iters
                n_arm = max(acc["n_arm"], 1)
                msg = dict(gen_loss=acc["gen"] / max(acc["n_gen"], 1),
                           critic_loss=acc["critic"] / n,
                           gen_gnorm=acc["gnorm"], critic_gnorm=acc["cnorm"],
                           gen_lr=gen_opt.param_groups[0]["lr"],
                           critic_lr=critic_opt.param_groups[0]["lr"],
                           ostep=ostep, sps=it / el)
                if acc["n_arm"]:
                    msg.update(arm_sync=acc["arm_sync"] / n_arm,
                               arm_id=acc["arm_id"] / n_arm,
                               arm_tex=acc["arm_tex"] / n_arm,
                               arm_sync_conf=acc["arm_sync_conf"] / n_arm,
                               arm_csim=acc["arm_csim"] / n_arm,
                               arm_lapvar=acc["arm_lapvar"] / n_arm)
                swan.log(msg, step=it)
                arm_str = ""
                if acc["n_arm"]:
                    arm_str = (f" | arm_s {msg['arm_sync']:.3f} "
                               f"arm_i {msg['arm_id']:.3f} "
                               f"arm_t {msg['arm_tex']:.3f} "
                               f"(conf {msg['arm_sync_conf']:.2f} "
                               f"csim {msg['arm_csim']:.3f} "
                               f"lap {msg['arm_lapvar']:.2f})")
                print(f"[dmd] it {it}/{args.steps} ostep {ostep} "
                      f"gen {msg['gen_loss']:.4f} critic {msg['critic_loss']:.4f} "
                      f"{msg['sps']:.2f} it/s mem "
                      f"{torch.cuda.max_memory_allocated()/2**30:.1f}G"
                      f"{arm_str}", flush=True)
                acc.update({"gen": 0.0, "critic": 0.0, "n_gen": 0,
                            "arm_sync": 0.0, "arm_id": 0.0, "arm_tex": 0.0,
                            "arm_sync_conf": 0.0, "arm_csim": 0.0,
                            "arm_lapvar": 0.0, "n_arm": 0})
            if rank == 0 and it % args.preview_iters == 0:
                _preview(pipe, fixed_batch, pemb, args.n_blocks, device, it)
            if rank == 0 and it % args.ckpt_iters == 0:
                _save(pipe, critic_pipe, ema, ostep, it)
                _eval_hook(pipe, ds, pemb, device, it)
    if rank == 0:
        _save(pipe, critic_pipe, ema, ostep, it, final=True)
    dist.destroy_process_group()


@torch.no_grad()
def _preview(pipe, fb, pemb, n_blocks, device, step):
    try:
        from torchvision.io import write_video
        pipe.kv_cache_clean = None                      # batch-1 caches
        fcond = {"prompt_embeds": pemb.expand(1, -1, -1),
                 "audio_emb": fb["audio_emb"], "y": fb["y"]}
        g = torch.Generator(device=device).manual_seed(1234)
        noise = torch.randn(1, n_blocks * 4, 16, 60, 104, generator=g,
                            device=device, dtype=torch.bfloat16)
        # rollout re-enables grad internally; detach right after
        committed = rollout_grad_windows(pipe, noise, fcond, n_blocks,
                                         initial_latent=fb["noisy"][:, :1])
        x = torch.cat([fb["noisy"][:, :1]] + [c.detach() for c in committed], dim=1)
        del committed
        pv = pipe.vae.decode_to_pixel(x[:1], use_cache=False)[0]   # [F,3,H,W]
        expected_frames = 4 * (x.shape[1] - 1) + 1
        if pv.shape[0] != expected_frames:
            raise RuntimeError(
                f"expected {expected_frames} decoded frames, got {pv.shape[0]}")
        comb = ((pv.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).cpu()
        os.makedirs(f"{OUT}/preview", exist_ok=True)
        path = f"{OUT}/preview/step_{step:06d}.mp4"
        write_video(path, comb.permute(0, 2, 3, 1), fps=16)
        pipe.kv_cache_clean = None                      # rebuild at train batch
        if swan is not None:
            try:
                import imageio.v2 as imageio
                frames = comb.permute(0, 2, 3, 1)[::2]
                frames = torch.nn.functional.interpolate(
                    frames.permute(0, 3, 1, 2).float(),
                    scale_factor=0.4, mode="bilinear").to(torch.uint8)
                gpath = path.replace(".mp4", ".gif")
                imageio.mimsave(gpath, list(frames.permute(0, 2, 3, 1).numpy()),
                                duration=0.125, loop=0)
                swan.log({"preview": _log.video(gpath)}, step=step)
            except Exception as e:
                print(f"swan preview failed: {e}", flush=True)
    except Exception as e:
        print(f"preview failed: {e}", flush=True)


def _save(pipe, critic_pipe, ema, ostep, it, final=False):
    gen = pipe.generator.module if hasattr(pipe.generator, "module") else pipe.generator
    cri = critic_pipe.generator.module if hasattr(critic_pipe.generator, "module") \
        else critic_pipe.generator
    m = gen.model
    pack = {"generator": {"adaptor": m.audio_adaptor.state_dict(),
                          "lora": {k: v for k, v in m.state_dict().items()
                                   if "lora_" in k}},
            "critic": cri.model.state_dict(),
            "ema": ema.shadow if ema is not None else None,
            "step": ostep, "iter": it}
    name = f"dmd_step{ostep:06d}_it{it:06d}{'_final' if final else ''}.pt"
    torch.save(pack, os.path.join(OUT, name))
    print(f"saved {name}", flush=True)


if __name__ == "__main__":
    main()
