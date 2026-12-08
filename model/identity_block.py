"""latent-MARLIN: MAE pretraining on latent windows, ViT-small spec
(dim 384, 12 enc blocks, 6 heads — mirroring marlin_vit_small_ytf).

Input window: [B, 16, 4, 32, 40] (16 latent ch, 4 latent frames, mouth
latent region). Tubelet (2,4,4) -> 160 tokens. Tube-mask 90%, encoder on
visible, light decoder reconstructs masked latent values (MSE).

Train: AdamW lr 1e-3 + cosine, batch 64, 100 epochs, early-stop on val.
Data: <FF_CACHE>/lfp/identity_block/{train,val}.pt
Output: <FF_OUTPUT>/identity_block/ckpt.pt + train.log
"""
import json
import os
import paths
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_float32_matmul_precision("high")
DEV = "cuda:0"
DATA = os.path.join(paths.CACHE_DIR, "lfp", "identity_block")
OUT = os.path.join(paths.OUTPUT_DIR, "identity_block")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "train.log"), "a")

TUBE_T = int(os.environ.get("LM_TUBE_T", "2"))
TUBE = (TUBE_T, 4, 4)
N_TIME = 4 // TUBE_T
N_TOKENS = N_TIME * 80
# Architecture/mask sizes are env-overridable (defaults = ViT-small).
DIM = int(os.environ.get("LM_DIM", "384"))
DEPTH = int(os.environ.get("LM_DEPTH", "12"))
HEADS = int(os.environ.get("LM_HEADS", "6"))
DEC_DIM = int(os.environ.get("LM_DEC_DIM", "192"))
DEC_DEPTH = int(os.environ.get("LM_DEC_DEPTH", "4"))
DEC_HEADS = int(os.environ.get("LM_DEC_HEADS", "4"))
MASK_RATIO = float(os.environ.get("LM_MASK", "0.9"))
WARMUP_EP = int(os.environ.get("LM_WARMUP", "5"))
BATCH = 64
LR = float(os.environ.get("LM_LR", "1e-3"))
EPOCHS = int(os.environ.get("LM_EPOCHS", "100"))
EXP = os.environ.get("LM_EXP", "latent_marlin_10k")
RESUME = os.environ.get("LM_RESUME", "")          # warm-start ckpt path


def log(m):
    print(m, flush=True)
    LOG.write(m + "\n")
    LOG.flush()


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, x):
        x = x + self.attn(*[self.n1(x)] * 3, need_weights=False)[0]
        x = x + self.mlp(self.n2(x))
        return x


class LatentMAE(nn.Module):
    def __init__(self, dim=DIM, depth=DEPTH, heads=HEADS,
                 dec_dim=DEC_DIM, dec_depth=DEC_DEPTH, dec_heads=DEC_HEADS,
                 tube_t=TUBE_T):
        super().__init__()
        self.tube_t = int(tube_t)
        self.n_tokens = (4 // self.tube_t) * 80
        self.embed = nn.Conv3d(16, dim, kernel_size=(self.tube_t, 4, 4),
                               stride=(self.tube_t, 4, 4))
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dec_dim)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.pos_d = nn.Parameter(torch.randn(1, self.n_tokens, dec_dim) * 0.02)
        self.dblocks = nn.ModuleList(
            [Block(dec_dim, dec_heads) for _ in range(dec_depth)])
        self.dnorm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, self.tube_t * 4 * 4 * 16)

    def patchify(self, x):
        return self.embed(x).flatten(2).transpose(1, 2)

    def forward(self, x, mask):
        # x [B,16,4,32,40]; mask [B,n_tokens] bool, True=visible.
        # MARLIN/VideoMAE convention: exactly k visible per sample (the mask
        # is built by argsort of random scores upstream, so all samples have
        # the same visible count and no padding ever enters attention).
        t = self.patchify(x) + self.pos
        B, N, C = t.shape
        vis = torch.cat([t[i, mask[i]] for i in range(B)], 0)
        for blk in self.blocks:
            vis = blk(vis)
        vis = self.norm(vis)
        v = self.proj(vis)
        d = self.mask_tok.to(v.dtype).expand(B, N, DEC_DIM).clone()
        for i in range(B):
            idx = mask[i].nonzero(as_tuple=True)[0]
            d[i, idx] = v[i * len(idx):(i + 1) * len(idx)]
        d = d + self.pos_d.to(d.dtype)
        for blk in self.dblocks:
            d = blk(d)
        d = self.dnorm(d)
        return self.head(d)


N_SPATIAL = 80      # 8 x 10 patches per temporal slice at 4x4 / 32x40


def pool_split(h):
    """-> (sym, anti) with sym [B,D] order-free and anti [B,D] order-carrying.

    With w_t = t - (n-1)/2 we have w_{n-1-t} = -w_t, so the antisymmetric block
    negates exactly under a frame reversal. Keeping the two as SEPARATE vectors
    (instead of concatenating them before one projection) lets the content loss
    and the order loss live in different output blocks, so they stop competing
    for the same unit sphere. See pool_tokens for the concatenated variant.
    """
    B, N, D = h.shape
    nt = N // N_SPATIAL
    ht = h.view(B, nt, N_SPATIAL, D).mean(2)
    sym = ht.mean(1)
    if nt < 2:
        return sym, torch.zeros_like(sym)
    w = torch.arange(nt, device=h.device, dtype=ht.dtype) - (nt - 1) / 2.0
    return sym, (ht * w[None, :, None]).mean(1)


def pool_tokens(h, mode="mean"):
    """Pool encoder tokens [B, n_tok, D] (time-major) into one vector.

    mode="mean":      plain token mean. Exactly invariant under a frame
                      permutation, because a permutation-equivariant encoder
                      maps reversed input to reversed token order and the mean
                      does not see the difference. That is why the exported
                      768-D feature measured revsep = 4.8e-5 for three epochs
                      no matter how hard the ranking losses pushed.

    mode="symanti":   concatenate the symmetric and the antisymmetric temporal
                      statistic. With w_t = t - (n-1)/2 we have w_{n-1-t} = -w_t,
                      so the second block negates exactly under frame reversal:
                      f(reverse(x)) != f(x) *by construction*, and a linear
                      readout can express any mix of order-free (appearance,
                      identity) and order-carrying (lip motion direction) content.
                      Returns [B, 2D]; use it for both the encoding and the probe.
    """
    B, N, D = h.shape
    nt = N // N_SPATIAL
    if mode == "mean" or nt < 2:
        return h.mean(1)
    ht = h.view(B, nt, N_SPATIAL, D).mean(2)                # spatial mean only
    sym = ht.mean(1)
    w = torch.arange(nt, device=h.device, dtype=ht.dtype) - (nt - 1) / 2.0
    anti = (ht * w[None, :, None]).mean(1)
    return torch.cat([sym, anti], dim=-1)


def unpatch(pred, x, tube_t=None):
    """pred [B,n_tokens,patch] -> [B,16,4,32,40]."""
    tt = TUBE[0] if tube_t is None else int(tube_t)
    B = x.shape[0]
    p = pred.reshape(B, 4 // tt, 8, 10, 16, tt, TUBE[1], TUBE[2])
    p = p.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return p.reshape(B, 16, 4, 32, 40)
    return p


def main():
    import swanlab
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

    swan = None
    if rank == 0:
        swan = swanlab.init(project="factor_forcing",
                            experiment_name=EXP,
                            config={"dim": DIM, "depth": DEPTH,
                                    "mask_ratio": MASK_RATIO, "batch": BATCH,
                                    "lr": LR, "epochs": EPOCHS,
                                    "world": world})
    tr = torch.load(f"{DATA}/train.pt", map_location="cpu")
    va = torch.load(f"{DATA}/val.pt", map_location="cpu")
    Xtr, Xva = tr["X"].float(), va["X"].float()
    model = LatentMAE().to(dev)
    if RESUME and os.path.exists(RESUME):
        model.load_state_dict(torch.load(RESUME, map_location="cpu"))
        if rank == 0:
            log(f"warm start from {RESUME}")
    if ddp:
        model = DDP(model, device_ids=[local])
    if rank == 0:
        log(f"train {Xtr.shape}, val {Xva.shape} | mask_ratio {MASK_RATIO} "
            f"dim {DIM}/{DEPTH}l | batch {BATCH}x{world} lr {LR}")
        n_param = sum(p.numel() for p in model.parameters())
        log(f"params {n_param/1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.05)
    import math
    # On interruption: save a checkpoint and close the logger cleanly (flush uploads).
    import signal as _sig

    def _term(signum, frame):
        if rank == 0:
            raw = model.module if ddp else model
            torch.save(raw.state_dict(), f"{OUT}/ckpt.pt")
            try:
                swan.finish()
            except Exception:
                pass
        os._exit(0)
    _sig.signal(_sig.SIGTERM, _term)
    _sig.signal(_sig.SIGINT, _term)

    n = Xtr.shape[0]
    best = 1e9
    for ep in range(EPOCHS):
        model.train()
        # Warmup + cosine schedule, applied manually.
        cur_lr = (LR * min(1.0, (ep + 1) / max(1, WARMUP_EP))
                  * 0.5 * (1 + math.cos(math.pi * ep / max(1, EPOCHS))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        # One permutation for all ranks, disjoint shards per rank: globally one full shuffle.
        g = torch.Generator().manual_seed(1234 + ep)
        perm = torch.randperm(n, generator=g)
        shard = perm[rank::world]
        ns = len(shard)
        tl = tc = 0
        t0 = time.time()
        for i in range(0, ns - BATCH + 1, BATCH):
            x = Xtr[shard[i:i + BATCH]].to(dev).permute(0, 2, 1, 3, 4)
            B_ = x.shape[0]
            # tube mask: 80 spatial slots, the same spatial block shares a mask across 2 frames.
            kvis = max(1, int(round(80 * (1 - MASK_RATIO))))
            smask = torch.zeros(B_, 80, dtype=torch.bool, device=dev)
            idx = torch.rand(B_, 80, device=dev).argsort(1)[:, :kvis]
            smax_ = smask.scatter(1, idx, True)
            mask = smax_.repeat_interleave(2, dim=1)        # [B,160] True=visible
            pred = model(x, mask)
            rec = unpatch(pred, x)
            loss = F.mse_loss(rec[~mask_exp(x, mask)], x[~mask_exp(x, mask)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += float(loss)
            tc += 1
            if rank == 0:
                swan.log({"train_loss_iter": float(loss)},
                         step=ep * (ns // BATCH) + tc)
        if ddp:
            t_t = torch.tensor([tl, float(tc)], device=dev)
            dist.all_reduce(t_t)
            tl, tc = float(t_t[0]), float(t_t[1])
        # val: rank 0 evaluates everything, other ranks wait at the barrier.
        if rank == 0:
            model.eval()
            with torch.no_grad():
                vl = vc = 0
                for i in range(0, Xva.shape[0] - BATCH + 1, BATCH):
                    x = Xva[i:i + BATCH].to(dev).permute(0, 2, 1, 3, 4)
                    B_ = x.shape[0]
                    kvis = max(1, int(round(80 * (1 - MASK_RATIO))))
                    smask = torch.zeros(B_, 80, dtype=torch.bool, device=dev)
                    idx = torch.rand(B_, 80, device=dev).argsort(1)[:, :kvis]
                    smax_ = smask.scatter(1, idx, True)
                    mask = smax_.repeat_interleave(2, dim=1)
                    pred = model(x, mask)
                    rec = unpatch(pred, x)
                    m = mask_exp(x, mask)
                    vl += float(F.mse_loss(rec[~m], x[~m]))
                    vc += 1
            el = time.time() - t0
            log(f"ep {ep} train {tl/tc:.5f} val {vl/max(vc,1):.5f} {el:.0f}s")
            swan.log({"train_loss": tl / tc, "val_loss": vl / max(vc, 1),
                      "lr": cur_lr}, step=ep)
            raw = model.module if ddp else model
            if vl / max(vc, 1) < best:
                best = vl / max(vc, 1)
                torch.save(raw.state_dict(), f"{OUT}/ckpt_best.pt")
            if ep % 10 == 0:
                torch.save(raw.state_dict(), f"{OUT}/ckpt.pt")
            if ep % 50 == 0:                       # numbered archive for later model selection
                torch.save(raw.state_dict(), f"{OUT}/ckpt_ep{ep:04d}.pt")
        if ddp:
            dist.barrier()
    if rank == 0:
        log("DONE")
        swan.finish()


def mask_exp(x, mask, tube_t=None):
    """mask [B,n_tokens] -> [B,16,4,32,40] bool (True=visible)."""
    tt = TUBE[0] if tube_t is None else int(tube_t)
    B = x.shape[0]
    m = mask.reshape(B, 4 // tt, 8, 10)
    m = m.repeat_interleave(tt, 1).repeat_interleave(TUBE[1], 2) \
         .repeat_interleave(TUBE[2], 3)
    return m.unsqueeze(1).expand(B, 16, 4, 32, 40)


if __name__ == "__main__":
    main()
