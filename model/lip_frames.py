"""Frame-by-frame ViT lip encoder trained in the VAE LATENT domain.

No pixels, no MARLIN, no regeneration. The input is the VAE latent itself: a
4-latent lip crop [4, 16, 32, 40] that already exists on disk in
lip_distill_data_10k. The encoder is a ViT whose tokens are indexed by LATENT
frame, and the export is [B, 4, 768] -- one 768-D vector per latent, no pooling
across time.

Why latent-domain and not pixel-domain: the thing this encoder feeds is a
training loss computed on VAE latents during DMD. A pixel-side teacher would
force a decode at every step for a quantity the loss never uses; the latent is
the space the generator actually lives in.

Loss, in the required order
--------------------------
The reconstruction error is computed PER LATENT FRAME first and only then
averaged:

    l_frame = ((rec_t - x_t) ** 2).mean(over C,H,W)     -> [B, 4]
    loss    = l_frame.mean()

Averaging the features before the loss would let three well-reconstructed
latents pay for one bad one; per-frame first keeps every latent accountable,
which is the whole point of a per-frame encoder.

The mask follows the same rule: MAE-style visible-token selection, but the error
is reported and optimised per latent frame so an easily predictable slot cannot
mask a badly predicted one.

Usage: torchrun --nproc_per_node=2 _train_latent_perframe.py
"""
import json
import math
import os
import paths

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model.identity_block import Block, TUBE_T

DIM = int(os.environ["LM_DIM"])
DEPTH = int(os.environ["LM_DEPTH"])
HEADS = int(os.environ["LM_HEADS"])
DEC_DIM = int(os.environ["LM_DEC_DIM"])
DEC_DEPTH = int(os.environ["LM_DEC_DEPTH"])
DEC_HEADS = int(os.environ["LM_DEC_HEADS"])
ARCH = {"dim": DIM, "depth": DEPTH, "heads": HEADS, "dec_dim": DEC_DIM,
        "dec_depth": DEC_DEPTH, "dec_heads": DEC_HEADS, "tube_t": int(TUBE_T)}
if TUBE_T != 1:
    raise SystemExit("per-frame export needs LM_TUBE_T=1")

N_LAT = 4
EXP = os.environ.get("LIP_EXP", "latent_perframe")
DATA = os.environ.get("LIP_DATA", os.path.join(paths.DATA_DIR, "lfp", "lip_distill"))
OUT = os.environ.get("LIP_OUT", os.path.join(paths.OUTPUT_DIR, f"{EXP}_ckpt"))
EPOCHS = int(os.environ.get("LIP_EPOCHS", "40"))
MON_DIR = os.environ.get("LIP_MON_DIR", os.path.join(paths.CACHE_DIR, "lfp", "monitor_latents"))
MON_LOG = os.environ.get("LIP_MON_LOG", os.path.join(paths.OUTPUT_DIR, "lip_space_monitor.jsonl"))
BATCH = int(os.environ.get("LIP_BATCH", "64"))
LR = float(os.environ.get("LIP_LR", "1e-4"))
MASK_RATIO = float(os.environ.get("LIP_MASK_RATIO", "0.5"))
MASK_W = float(os.environ.get("LIP_MASK_W", "1.0"))
PROJ_DIM = int(os.environ.get("LIP_PROJ_DIM", "768"))
# ---- self-supervised temporal constraints -----------------------------------
# gamma is calibrated, not guessed: for unit vectors at cosine distance d the
# per-dimension spread across slots is about sqrt(2d/PROJ_DIM), so d=0.038 (the
# per-latent neighbour distance MARLIN's own features exhibit) needs
# gamma ~= 0.007.  Measured empirically at 0.006997 for exactly that distance.
VAR_W = float(os.environ.get("LIP_VAR_W", "1.0"))
VAR_GAMMA = float(os.environ.get("LIP_VAR_GAMMA", "0.007"))
MONO_W = float(os.environ.get("LIP_MONO_W", "1.0"))
MONO_MARGIN = float(os.environ.get("LIP_MONO_MARGIN", "0.01"))
ORD_W = float(os.environ.get("LIP_ORD_W", "0.5"))
ORD_SEP = float(os.environ.get("LIP_ORD_SEP", "0.02"))
# even-spacing weight and the tolerated max/min ratio between adjacent gaps.
# A ratio hinge rather than a dispersion measure: dispersion is minimised by
# sending every gap to zero, and two such variants did collapse the temporal
# structure. 2.0 means "adjacent gaps may differ by up to 2x for free"; the
# measured pathological 0.151 vs 0.772 is 5.1x, i.e. log(5.1/2.0)=0.94 of penalty.
CKPT = os.environ.get("LIP_CKPT", "1") == "1"
START_EP = int(os.environ.get("LIP_START_EPOCH", "0"))
RESUME = os.environ.get("LIP_RESUME", "")
MAX_TRAIN = int(os.environ.get("LIP_MAX_TRAIN", "0"))
MAX_VAL = int(os.environ.get("LIP_MAX_VAL", "0"))
NO_SWAN = os.environ.get("LIP_NO_SWAN", "0") == "1"


def log(rank, msg):
    if rank == 0:
        print(msg, flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "train.log"), "a") as f:
            f.write(msg + "\n")


def frame_mask(n_frames, n_tok, device, ratio):
    """[n_frames, n_tok] bool, True = visible, SAME visible count in every row.

    Per FRAME now, not per 4-frame window: frames are encoded independently, so
    each latent is masked on its own 80 patches. A uniform count keeps the
    attention input rectangular, so nothing ever pads or masks a key.

    The previous windowed version is gone along with the window. Its spatial-major
    indexing was also wrong (s*n_time+t written onto a time-major token array),
    which is why "the same spatial positions visible at all four times" never
    actually held.
    """
    k = max(1, int(round(n_tok * (1 - ratio))))
    idx = torch.rand(n_frames, n_tok, device=device).argsort(dim=1)[:, :k]
    mask = torch.zeros(n_frames, n_tok, dtype=torch.bool, device=device)
    mask.scatter_(1, idx, True)
    return mask


def frame_mask_exp(x, mask):
    """[B*T,80] mask -> [B,C,T,H,W] bool, True = visible. Mirrors the pooling."""
    B, C, T, H, W = x.shape
    p = 4
    m = mask.view(B, T, H // p, W // p)
    m = m.repeat_interleave(p, 2).repeat_interleave(p, 3)      # [B,T,H,W]
    return m.unsqueeze(1).expand(B, C, T, H, W)


class FrameLatentEncoder(torch.nn.Module):
    """ONE VAE latent frame -> ONE 768-d vector. Frame-by-frame, any length.

    Three design decisions, each forced by a measurement rather than taste.

    1. FRAMES ARE INDEPENDENT. T is folded into the batch, so the encoder has no
       notion of a window: a clip of 20 latents is 20 independent calls, and any
       length works. Previously all 4 latents of a window shared one attention
       pool, which made the window size part of the architecture for no reason --
       a lip frame's semantics should not depend on which other frames happened
       to be batched with it.

    2. THE DECODER SEES ONLY THE EXPORTED FEATURE. This is the fix for the
       degeneration measured on the 4-frame version: there, the decoder consumed
       the raw token embeddings (`enc.proj(vis)`) and the exported feature was a
       dead-end branch. A gradient check proved it -- backpropagating the
       reconstruction loss left `proj.weight.grad is None` -- so `proj` and the
       features were trained ONLY by the temporal constraints, which have no
       content term. The space then inflated without bound: on inputs that were
       FIXED (teacher and GT, no student involved) the teacher-GT distance in the
       probe grew 6.4x over 29 epochs, from 0.0676 to 0.4334, and all three
       probes converged to ~0.4, i.e. the space became content-blind.

    3. POSITION IS SPATIAL ONLY. `pos` is 80 entries, one per patch of a single
       frame, so it tells the encoder where a patch is inside the face. There is
       no temporal position to leak, because every frame is encoded alone -- which
       is what the earlier "no position" requirement was really asking for. With
       a shared 4-frame pool, temporal position was the thing slots were being
       identified by: feeding the SAME latent in all four slots still left 0.711
       cosine distance, and zeroing it drove every gap to exactly 0.000.

    `ckpt` recomputes block activations in the backward. The temporal constraints
    need a second and third forward of the same batch (reversed / shuffled), and
    three retained graphs do not fit otherwise.
    """

    def __init__(self, dim=DIM, depth=DEPTH, heads=HEADS, dec_dim=DEC_DIM,
                 dec_depth=DEC_DEPTH, dec_heads=DEC_HEADS, proj_dim=PROJ_DIM):
        super().__init__()
        # [N,16,32,40] -> [N,dim,8,10] -> 80 tokens
        self.embed = torch.nn.Conv2d(16, dim, kernel_size=4, stride=4)
        self.n_tok = (32 // 4) * (40 // 4)
        self.patch = 4
        self.pos = torch.nn.Parameter(torch.randn(1, self.n_tok, dim) * 0.02)
        self.blocks = torch.nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = torch.nn.LayerNorm(dim)
        self.proj = torch.nn.Linear(dim, proj_dim)
        # decoder: the exported feature is its ONLY content input
        self.proj_d = torch.nn.Linear(proj_dim, dec_dim)
        self.pos_d = torch.nn.Parameter(torch.randn(1, self.n_tok, dec_dim) * 0.02)
        self.dblocks = torch.nn.ModuleList(
            [Block(dec_dim, dec_heads) for _ in range(dec_depth)])
        self.dnorm = torch.nn.LayerNorm(dec_dim)
        self.head = torch.nn.Linear(dec_dim, 16 * self.patch * self.patch)

    @staticmethod
    def flatten_frames(x):
        """[B,C,T,H,W] -> ([B*T,C,H,W], B, T). Accepts [B,C,H,W] as T=1."""
        if x.dim() == 4:
            return x, x.shape[0], 1
        B, C, T, H, W = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W), B, T

    def encode_frames(self, xf, mask=None, ckpt=False):
        """[N,16,32,40] (+ optional visible mask [N,80]) -> [N,proj_dim]."""
        t = self.embed(xf).flatten(2).transpose(1, 2) + self.pos   # [N,80,dim]
        if mask is not None:
            k = int(mask.sum(1)[0])
            idx = mask.nonzero(as_tuple=True)[1].view(t.shape[0], k)
            t = torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
        for blk in self.blocks:
            if ckpt:
                t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False)
            else:
                t = blk(t)
        h = self.norm(t).mean(1)                                   # [N,dim]
        return F.normalize(self.proj(h).float(), dim=-1)

    def decode_frames(self, f):
        """[N,proj_dim] -> [N,16,32,40]. No token embeddings, by construction."""
        N = f.shape[0]
        d = self.proj_d(f)[:, None, :] + self.pos_d                # [N,80,dec]
        for blk in self.dblocks:
            d = blk(d)
        p = self.head(self.dnorm(d))                               # [N,80,16*4*4]
        g = 32 // self.patch, 40 // self.patch
        p = p.reshape(N, g[0], g[1], 16, self.patch, self.patch)
        p = p.permute(0, 3, 1, 4, 2, 5)
        return p.reshape(N, 16, 32, 40)

    def forward(self, x, ckpt=False):
        """[B,C,T,H,W] -> features [B,T,proj_dim]."""
        xf, B, T = self.flatten_frames(x)
        return self.encode_frames(xf, None, ckpt).view(B, T, PROJ_DIM)

    def feat_and_recon(self, x, mask=None, ckpt=False, decode=True):
        """ONE encoder pass -> (per-frame features [B,T,P], reconstruction).

        `mask` is per FRAME now: [B*T, 80] with True = visible. Every frame keeps
        the same visible count, so no padding ever enters attention.
        """
        xf, B, T = self.flatten_frames(x)
        if mask is not None:
            mask = mask.reshape(B * T, -1)
            counts = mask.sum(1)
            if not bool((counts == counts[0]).all()):
                raise RuntimeError("every frame must keep the same visible count")
        f = self.encode_frames(xf, mask, ckpt)                     # [B*T,P]
        if not decode:
            return f.view(B, T, -1), None
        rec = self.decode_frames(f)                                # [B*T,16,32,40]
        rec = rec.view(B, T, 16, 32, 40).permute(0, 2, 1, 3, 4)
        return f.view(B, T, -1), rec                               # [B,16,T,32,40]



def per_frame_mse(rec, x):
    """MSE per latent frame, BEFORE averaging.

    rec/x are [B, C=16, T=4, H, W] -- time is dim 2, channels dim 1. Averaging
    over dims 2.. (leaving [B,16]) would silently collapse the latent axis and
    supervise channels instead; the reduction must be over channel+space so the
    surviving axis is time.
    """
    return (rec.float() - x.float()).pow(2).mean(dim=(1, 3, 4))   # [B, T]


def temporal_constraints(fp):
    """Self-supervised temporal structure on [B,T,768] per-frame features.

    Needed because pure reconstruction does not force frames to differ: the decoder
    gets one feature per frame and can afford to make them similar, and the export
    then drifts to near-identical vectors -- the failure measured on the old model,
    per-slot distance 0.00037 against a target that resolves 0.03832.

    Both terms are computed from fp alone. They used to need two extra encoder
    passes over a reversed and a shuffled copy of the window, which made sense when
    all four frames shared one attention pool: the permutation changed the output.
    With frame-independent encoding the encoder is exactly equivariant, so those
    passes returned fp.flip(1) and fp[:, perm] and nothing else. Computing them
    directly is the same quantity for a third of the compute.

    var   per-dimension spread ACROSS a clip's frames must reach a floor. Sets the
          absolute scale of frame-to-frame difference, so the other terms cannot be
          satisfied with infinitesimal differences. gamma is calibrated from the
          geometry: unit vectors at cosine distance d spread sqrt(2d/D) per dim, so
          d=0.038 -> gamma~0.007.
    mono  graded structure: the adjacent pair (gap 1) must be closer than the
          genuinely distant pair (first vs last frame) by a margin.
    ord   frames must not collapse onto their time-mirror image: every slot has to
          differ from the frame at the mirrored index. Per-frame hinge, so all slots
          must move rather than enough of them to lift a mean.
    """
    T = fp.shape[1]
    if T < 2:
        z = fp.sum() * 0.0
        return {"l_var": z, "l_mono": z, "l_rev": z, "l_shf": z,
                "d_adj": z, "d_gap2": z, "d_gap3": z, "d_far": z,
                "std_mean": z, "rev_sep": z, "shf_sep": z}
    d_pair = 1 - (fp[:, :-1] * fp[:, 1:]).sum(-1)      # [B,T-1] adjacent gaps
    d_adj = d_pair[:, 0]
    d_gap2 = d_pair[:, 1] if T > 2 else d_adj
    d_gap3 = d_pair[:, 2] if T > 3 else d_pair[:, -1]
    # genuinely distant pair: first vs last frame of the clip
    d_far = 1 - (fp[:, 0] * fp[:, -1]).sum(-1)         # [B]

    std_t = fp.std(dim=1)                              # [B,P] across frames
    l_var = F.relu(VAR_GAMMA - std_t).mean()
    l_mono = F.relu(d_adj - d_far + MONO_MARGIN).mean()

    # time-mirror and one random shuffle, both read straight off fp
    fr = fp.flip(1)
    rs = torch.randperm(T, device=fp.device)
    if T > 1 and bool((rs == torch.arange(T, device=fp.device)).all()):
        rs = rs.roll(1)
    fs = fp[:, rs]
    rev_t = 1 - (fr * fp).sum(-1)                      # [B,T]
    shf_t = 1 - (fs * fp).sum(-1)                      # [B,T]
    l_rev = F.relu(ORD_SEP - rev_t).mean(1).mean()
    l_shf = F.relu(ORD_SEP - shf_t).mean(1).mean()

    return {"l_var": l_var, "l_mono": l_mono, "l_rev": l_rev, "l_shf": l_shf,
            "d_adj": d_adj, "d_gap2": d_gap2, "d_gap3": d_gap3, "d_far": d_far,
            "std_mean": std_t.mean(), "rev_sep": rev_t.mean(1),
            "shf_sep": shf_t.mean(1)}


def metrics(model, x, full=False):
    """MAE loss on masked tokens, per latent frame then averaged, plus the
    self-supervised temporal constraints.

    `full` adds the unmasked reconstruction, which is DIAGNOSTIC only. It is off
    during training: holding it alongside the masked pass at bs64 pushed the peak
    to 94.9 GiB of 95.0 and OOMed, and the full-view term is not the objective
    MAE optimises -- the masked error is.
    """
    B, C, T, H, W = x.shape
    raw = model.module if hasattr(model, "module") else model

    if full:
        # diagnostic only: every patch visible
        fp, rec = raw.feat_and_recon(x, None, ckpt=False)
        lf_full = per_frame_mse(rec, x)
        l_full = lf_full.mean()
    else:
        lf_full = torch.zeros((B, T), device=x.device)
        l_full = torch.zeros((), device=x.device)

    # per-frame mask, one row per (sample, frame) because frames are encoded
    # independently now
    mask = frame_mask(B * T, raw.n_tok, x.device, MASK_RATIO)
    fp, recm = raw.feat_and_recon(x, mask, ckpt=CKPT)          # fp [B,T,P]
    mm = frame_mask_exp(x, mask)                   # True = visible
    wgt = (~mm).float()                            # True = masked
    err = (recm.float() - x.float()).pow(2) * wgt
    pf = err.sum(dim=(1, 3, 4))                    # [B,T]
    cnt = wgt.sum(dim=(1, 3, 4)).clamp_min(1.0)    # [B,T]
    lf_mask = pf / cnt
    l_mask = lf_mask.mean()

    # No extra forward passes for the reversed / shuffled views: with
    # frame-independent encoding the encoder is equivariant, so those views return
    # fp.flip(1) and fp[:, perm] exactly, and temporal_constraints derives them
    # from fp directly.
    tc = temporal_constraints(fp)

    loss = (l_full + MASK_W * l_mask
            + VAR_W * tc["l_var"] + MONO_W * tc["l_mono"]
            + ORD_W * (tc["l_rev"] + tc["l_shf"]))
    out = {"loss": loss, "l_full": l_full, "l_mask": l_mask,
           "lf_full": lf_full, "lf_mask": lf_mask, "f": fp}
    out.update(tc)
    return out


class Pack(Dataset):
    """X on disk is [T=4, C=16, H, W]; encoder wants [C, T, H, W]."""

    def __init__(self, X):
        self.X = X

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i].float().permute(1, 0, 2, 3)


def save_pack(model, path, epoch, score):
    raw = model.module if hasattr(model, "module") else model
    pack = {"model": raw.state_dict(),
            "export": "latent_perframe_frame", "proj_dim": PROJ_DIM,
            "arch": dict(dim=DIM, depth=DEPTH, heads=HEADS, dec_dim=DEC_DIM,
                         dec_depth=DEC_DEPTH, dec_heads=DEC_HEADS),
            "epoch": int(epoch), "val_score": float(score)}
    tmp = path + ".tmp"
    torch.save(pack, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def lip_space_probe(model, dev):
    """Distances between student / teacher / GT in the LIVE encoder's space.

    Measurement only: no gradient, no weight change. Runs the trainer's own
    in-memory encoder (not a checkpoint) so it reports the current state.

    The 30 triples are precomputed once offline. Student latents are a
    FROZEN rollout of ckpt_warmup_b7, so regenerating them every epoch would
    return the same numbers at the cost of a 14B forward pass per segment.

    Why the lip encoder's space and not raw L2: measured on the first two
    segments, student 0.2547 / 0.1044 vs teacher 0.2711 / 0.1100. The student
    sits CLOSER to GT in L2 because it is trained to regress GT latents and lands
    near the conditional mean -- so L2 would call the blurrier output better.
    """
    from model import lip_monitor as M
    raw = model.module if hasattr(model, "module") else model
    files = sorted(f for f in os.listdir(MON_DIR)
                   if f.startswith("seg_") and f.endswith(".pt"))
    if not files:
        return None
    was_training = raw.training
    raw.eval()
    rows = []
    for f in files:
        p = torch.load(os.path.join(MON_DIR, f), map_location="cpu",
                       weights_only=False)
        # GT gets its own track, student/teacher the teacher's canonical one.
        tr = p["lip_track"].float()
        tr_gt = p.get("lip_track_gt", tr).float()
        cs = M.crop_windows(p["student"].float(), tr)
        ct = M.crop_windows(p["teacher"].float(), tr)
        cg = M.crop_windows(p["gt"].float(), tr_gt)
        if cs is None or ct is None or cg is None:
            continue
        fs, ft, fg = (raw(c.to(dev).float().permute(0, 2, 1, 3, 4)).float()
                      for c in (cs, ct, cg))
        fs, ft, fg = (torch.nn.functional.normalize(x, dim=-1)
                      for x in (fs, ft, fg))
        # identity-excluded shuffle, shared across windows so the number is a
        # property of the space rather than of one lucky permutation
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(4, generator=g)
        if bool((perm == torch.arange(4)).all()):
            perm = perm.roll(1)
        rows.append({"seg": int(p["seg"]),
                     "student": M.dcos(fs, fg),
                     "teacher": M.dcos(ft, fg),
                     "gt_shuf": M.dcos(fg[:, perm], fg),
                     "student_teacher": M.dcos(fs, ft)})
        del cs, ct, cg, fs, ft, fg, p
    if was_training:
        raw.train()
    if not rows:
        return None
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    s, t = mean("student"), mean("teacher")
    return {"n": len(rows), "student_gt": s, "teacher_gt": t,
            "gt_shuf_gt": mean("gt_shuf"),
            "student_teacher": mean("student_teacher"),
            # fraction of segments where student is farther than the teacher: a
            # mean gap alone can come from a handful of bad segments
            "student_worse_frac": sum(1 for r in rows
                                      if r["student"] > r["teacher"]) / len(rows),
            "shuffle_worse_frac": sum(1 for r in rows
                                      if r["gt_shuf"] > r["student"]) / len(rows)}


def log_lip_probe(rank, tag, res, swan=None, path=None):
    if res is None:
        log(rank, f"{tag} LIPPROBE unavailable (no cached triples)")
        return
    log(rank, f"{tag} LIPPROBE n{res['n']} "
              f"student-GT {res['student_gt']:.5f} "
              f"teacher-GT {res['teacher_gt']:.5f} "
              f"gt_shuf-GT {res['gt_shuf_gt']:.5f} "
              f"student-teacher {res['student_teacher']:.5f} "
              f"| student_worse {res['student_worse_frac']*100:.0f}% "
              f"shuffle_worse {res['shuffle_worse_frac']*100:.0f}%")
    if swan is not None:
        swan.log({f"lip/{k}": v for k, v in res.items() if k != "n"}, step=tag)
    if path:
        with open(path, "a") as fh:
            fh.write(json.dumps({"tag": tag, **res}) + "\n")


def main():
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local)
    dev = torch.device(f"cuda:{local}")
    torch.manual_seed(2026 + rank)
    os.makedirs(OUT, exist_ok=True)
    swan = None
    if rank == 0 and not NO_SWAN:
        import swanlab
        swan = swanlab.init(project="factor_forcing", experiment_name=EXP,
                            config={"epochs": EPOCHS, "batch": BATCH, "lr": LR,
                                    "mask": MASK_RATIO, "mask_w": MASK_W,
                                    "arch": ARCH, "data": DATA,
                                    "domain": "vae_latent", "world": world})

    tr = torch.load(f"{DATA}/train.pt", map_location="cpu", weights_only=False,
                    mmap=True)
    va = torch.load(f"{DATA}/val.pt", map_location="cpu", weights_only=False,
                    mmap=True)
    Xtr, Xva = tr["X"], va["X"]
    if MAX_TRAIN > 0:
        Xtr = Xtr[:MAX_TRAIN]
    if MAX_VAL > 0:
        Xva = Xva[:MAX_VAL]

    model = FrameLatentEncoder().to(dev)
    if RESUME:
        sd = torch.load(RESUME, map_location="cpu", weights_only=False)
        if sd.get("export") not in (None, "latent_perframe_frame"):
            raise SystemExit(f"[lip] {RESUME} is {sd.get('export')!r}, not the "
                             f"per-frame architecture")
        model.load_state_dict(sd["model"])
        log(rank, f"resumed weights from {RESUME}")
    if ddp:
        model = DDP(model, device_ids=[local], find_unused_parameters=False,
                    static_graph=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.02)
    log(rank, f"train {tuple(Xtr.shape)} val {tuple(Xva.shape)} "
              f"batch {BATCH}x{world} lr {LR} arch {ARCH} "
              f"domain vae_latent export [B,T,{PROJ_DIM}] frame-independent")

    kw = dict(num_workers=8, pin_memory=True, persistent_workers=True,
              prefetch_factor=4)
    tloader = DataLoader(Pack(Xtr), batch_size=BATCH, shuffle=True, **kw)
    vloader = DataLoader(Pack(Xva), batch_size=BATCH, shuffle=False, **kw)

    best = 1e9
    vm = {"loss": 1e9}
    if rank == 0:
        log_lip_probe(rank, "start", lip_space_probe(model, dev), swan, MON_LOG)
    if ddp:
        dist.barrier()
    for ep in range(START_EP, EPOCHS):
        run, nb = {}, 0
        for bi, x in enumerate(tloader):
            x = x.to(dev, non_blocking=True)
            m = metrics(model, x, full=False)
            opt.zero_grad(set_to_none=True)
            m["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            nb += 1
            for k in ("loss", "l_full", "l_mask", "l_var", "l_mono",
                      "l_rev", "l_shf", "d_adj", "d_gap2", "d_gap3", "d_far",
                      "std_mean", "rev_sep", "shf_sep"):
                run[k] = run.get(k, 0.0) + float(m[k].mean().detach())
            lf = m["lf_mask"]      # per-frame masked error, the objective
            for t in range(lf.shape[1]):
                run[f"f{t}"] = run.get(f"f{t}", 0.0) + float(
                    lf[:, t].mean().detach())
            if rank == 0 and (bi % 20 == 0 or bi < 3):
                print(f"ep{ep} it{bi}/{len(tloader)} "
                      f"loss {float(m['loss']):.4f} "
                      f"mask {float(m['l_mask']):.4f} "
                      f"d_adj {float(m['d_adj'].mean()):.5f} "
                      f"d_far {float(m['d_far'].mean()):.5f} "
                      f"rev_sep {float(m['rev_sep'].mean()):.5f} "
                      f"shf_sep {float(m['shf_sep'].mean()):.5f} "
                      f"per-frame [{', '.join(f'{float(lf[:, t].mean()):.4f}' for t in range(lf.shape[1]))}]",
                      flush=True)
        trm = {k: v / max(nb, 1) for k, v in run.items()}
        model.eval()
        acc, nv = {}, 0
        with torch.no_grad():
            for x in vloader:
                x = x.to(dev)
                m = metrics(model, x, full=True)
                bs = x.shape[0]
                nv += bs
                for k in ("loss", "l_full", "l_mask", "l_var", "l_mono",
                          "l_rev", "l_shf", "d_adj", "d_gap2", "d_gap3", "d_far",
                          "std_mean", "rev_sep", "shf_sep"):
                    acc[k] = acc.get(k, 0.0) + float(m[k].mean()) * bs
                for t in range(m["lf_full"].shape[1]):
                    acc[f"f{t}"] = acc.get(f"f{t}", 0.0) + float(
                        m["lf_full"][:, t].mean()) * bs
        model.train()
        vm = {k: v / max(nv, 1) for k, v in acc.items()}
        log(rank, f"ep{ep} TRAIN " + " ".join(f"{k} {v:.6f}" for k, v in trm.items()))
        log(rank, f"ep{ep} VAL n{nv} " + " ".join(f"{k} {v:.6f}" for k, v in vm.items()))
        if rank == 0:
            # measurement only: runs after validation, changes no weights
            log_lip_probe(rank, f"ep{ep}", lip_space_probe(model, dev), swan,
                          MON_LOG)
        if ddp:
            # rank 0 spends ~10 s on the probe; keep the ranks together before
            # the next epoch's first collective
            dist.barrier()
        if rank == 0 and swan is not None:
            swan.log({f"tr/{k}": v for k, v in trm.items()}, step=ep)
            swan.log({f"va/{k}": v for k, v in vm.items()}, step=ep)
        if rank == 0 and vm["loss"] < best:
            best = vm["loss"]
            save_pack(model, os.path.join(OUT, "best.pt"), ep, best)
            log(rank, f"ep{ep} saved best (val loss {best:.6f})")
        if rank == 0 and ep % 5 == 0:
            save_pack(model, os.path.join(OUT, f"ep{ep}.pt"), ep, vm["loss"])
    if rank == 0:
        save_pack(model, os.path.join(OUT, "last.pt"), EPOCHS, vm["loss"])


if __name__ == "__main__":
    main()
