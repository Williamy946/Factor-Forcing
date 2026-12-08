"""Per-latent ArcFace residual distillation on GT VAE-latent face crops.

The model predicts the deviation from the training-mean ArcFace embedding, so a
constant mean predictor cannot look successful merely because ArcFace features
are anisotropic. Source-balanced batches additionally distill same/different
identity similarity geometry. No temporal pooling or reconstruction objective.
"""
import argparse
import json
import math
import os
import paths
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.identity_block import Block


class IdentityLatentEncoder(nn.Module):
    """One latent face -> ArcFace residual, with an optional MAE decoder."""

    def __init__(self, dim=1024, depth=24, heads=16, out_dim=512,
                 recon_dim=0, recon_depth=0, recon_heads=1):
        super().__init__()
        self.embed = nn.Conv2d(16, dim, kernel_size=4, stride=4)
        self.n_tok = 80
        self.pos = nn.Parameter(torch.randn(1, self.n_tok, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim)
        self.mu = nn.Parameter(torch.zeros(out_dim), requires_grad=False)
        self.res_scale = nn.Parameter(torch.ones(()), requires_grad=False)
        self.recon_enabled = recon_dim > 0 and recon_depth > 0
        if self.recon_enabled:
            self.recon_proj = nn.Linear(dim, recon_dim)
            self.recon_mask = nn.Parameter(torch.randn(1, 1, recon_dim) * 0.02)
            self.recon_pos = nn.Parameter(torch.randn(1, self.n_tok, recon_dim) * 0.02)
            self.recon_blocks = nn.ModuleList(
                [Block(recon_dim, recon_heads) for _ in range(recon_depth)])
            self.recon_norm = nn.LayerNorm(recon_dim)
            self.recon_head = nn.Linear(recon_dim, 4 * 4 * 16)
        self.arch = {"dim": dim, "depth": depth, "heads": heads, "out_dim": out_dim,
                     "recon_dim": recon_dim, "recon_depth": recon_depth,
                     "recon_heads": recon_heads}

    def set_stats(self, mu, res_scale):
        with torch.no_grad():
            self.mu.copy_(mu.detach().float().cpu())
            self.res_scale.copy_(res_scale.detach().float().cpu().clamp_min(1e-12))

    def encode_tokens(self, tokens, grad_ckpt):
        for blk in self.blocks:
            if grad_ckpt and self.training:
                tokens = torch.utils.checkpoint.checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
        return tokens

    def compose(self, residual):
        mu = self.mu.to(residual.device, residual.dtype)
        return F.normalize(mu.unsqueeze(0) + residual, dim=-1)

    def forward(self, x, grad_ckpt=False, mask_ratio=0.0, generator=None):
        tokens = self.embed(x).flatten(2).transpose(1, 2)
        if mask_ratio > 0:
            if not self.recon_enabled:
                raise ValueError("masked reconstruction requires a configured recon decoder")
            batch, n_tok, width = tokens.shape
            n_mask = int(round(n_tok * mask_ratio))
            if not 0 < n_mask < n_tok:
                raise ValueError(f"mask_ratio {mask_ratio} must leave visible and masked tokens")
            noise = torch.rand(batch, n_tok, device=x.device, generator=generator)
            order = noise.argsort(dim=1)
            mask_idx, keep_idx = order[:, :n_mask], order[:, n_mask:]
            mask = torch.zeros(batch, n_tok, dtype=torch.bool, device=x.device)
            mask.scatter_(1, mask_idx, True)
            visible = tokens.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, width))
            visible_pos = self.pos.expand(batch, -1, -1).gather(
                1, keep_idx.unsqueeze(-1).expand(-1, -1, width))
            visible = self.encode_tokens(visible + visible_pos, grad_ckpt)
            residual = self.head(self.norm(visible.mean(1))).float()

            projected = self.recon_proj(visible)
            decoded = self.recon_mask.to(projected.dtype).expand(batch, n_tok, -1).clone()
            decoded.scatter_(1, keep_idx.unsqueeze(-1).expand(-1, -1, decoded.shape[-1]),
                             projected)
            decoded = decoded + self.recon_pos.to(decoded.dtype)
            for blk in self.recon_blocks:
                decoded = blk(decoded)
            reconstructed = self.recon_head(self.recon_norm(decoded)).float()
            target = F.unfold(x, kernel_size=4, stride=4).transpose(1, 2).float()
            return residual, self.compose(residual), reconstructed, target, mask

        tokens = self.encode_tokens(tokens + self.pos, grad_ckpt)
        residual = self.head(self.norm(tokens.mean(1))).float()
        return residual, self.compose(residual)


def pair_masks(src):
    same = src[:, None] == src[None, :]
    upper = torch.ones_like(same, dtype=torch.bool).triu(1)
    return same & upper, (~same) & upper


def domain_pair_masks(src, domain):
    """Same-identity cross-model pairs and cross-identity GT-only pairs."""
    same = src[:, None] == src[None, :]
    upper = torch.ones_like(same, dtype=torch.bool).triu(1)
    different_domain = domain[:, None] != domain[None, :]
    both_gt = (domain[:, None] == 0) & (domain[None, :] == 0)
    return same & different_domain & upper, (~same) & both_gt & upper


def temporal_pair_mask(src, domain):
    """Same identity and same model domain, excluding self-pairs."""
    same = src[:, None] == src[None, :]
    same_domain = domain[:, None] == domain[None, :]
    upper = torch.ones_like(same, dtype=torch.bool).triu(1)
    return same & same_domain & upper


def masked_mse(sim, target, mask):
    if not bool(mask.any()):
        return None
    return (sim[mask] - target[mask]).pow(2).mean()


def supervised_contrastive(q, src, temperature):
    eye = torch.eye(len(q), dtype=torch.bool, device=q.device)
    positive = (src[:, None] == src[None, :]) & ~eye
    logits = (q @ q.T) / temperature
    logits = logits.masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    # Avoid -inf diagonal entries becoming NaN through -inf * 0.
    log_prob = log_prob.masked_fill(~positive, 0.0)
    count = positive.sum(dim=1)
    valid = count > 0
    if not bool(valid.any()):
        return q.sum() * 0.0
    per_sample = -(log_prob * positive.float()).sum(dim=1) / count.clamp_min(1)
    return per_sample[valid].mean()


def trajectory_losses(q, y, seg, domain, latent, ref):
    """Distill full identity curves and early/late drift per segment/domain."""
    if ref is None:
        zero = q.sum() * 0.0
        return zero, zero, zero, zero
    y = F.normalize(y.float(), dim=-1)
    ref = F.normalize(ref.float(), dim=-1)
    sim_q = (q * ref).sum(dim=-1)
    sim_a = (y * ref).sum(dim=-1)
    curves, drift_losses, drift_pred, drift_target = [], [], [], []
    for seg_id in torch.unique(seg):
        segment = seg == seg_id
        curves.append(F.smooth_l1_loss(sim_q[segment], sim_a[segment]))
        for domain_id in (0, 1, 2):
            subset = segment & (domain == domain_id)
            early = subset & (latent < 10)
            late = subset & (latent >= 10)
            if not bool(early.any()) or not bool(late.any()):
                continue
            dq = sim_q[late].mean() - sim_q[early].mean()
            da = sim_a[late].mean() - sim_a[early].mean()
            drift_losses.append(F.smooth_l1_loss(dq, da))
            drift_pred.append(dq.detach())
            drift_target.append(da.detach())
    l_curve = torch.stack(curves).mean() if curves else q.sum() * 0.0
    if drift_losses:
        l_drift = torch.stack(drift_losses).mean()
        pred = torch.stack(drift_pred).mean()
        target = torch.stack(drift_target).mean()
    else:
        l_drift = q.sum() * 0.0
        pred = l_drift.detach()
        target = l_drift.detach()
    return l_curve, l_drift, pred, target


def loss_and_outputs(model, x, y, src, pair_w, grad_ckpt=False,
                     mask_ratio=0.0, recon_w=0.0, res_w=1.0,
                     con_w=0.0, con_temperature=0.1, domain=None, diverse_w=0.2,
                     temporal_w=0.0, seg=None, latent=None, ref=None,
                     curve_w=0.0, drift_w=0.0):
    raw = model.module if hasattr(model, "module") else model
    mu = raw.mu.to(x.device, torch.float32)
    target_res = y.float() - mu
    # Calling the DDP wrapper (rather than raw submodules) is required for its
    # backward hooks to average gradients across ranks. Identity/pair losses
    # always use the complete face; only reconstruction sees masked tokens.
    res, q = model(x, grad_ckpt)
    if mask_ratio > 0:
        _, _, reconstructed, target, mask = model(x, grad_ckpt, mask_ratio)
        token_mse = (reconstructed - target).pow(2).mean(dim=-1)
        l_recon = token_mse[mask].mean()
    else:
        l_recon = target_res.new_zeros(())
    l_res = (res - target_res).pow(2).mean() / raw.res_scale.to(x.device, torch.float32)
    yn = F.normalize(y.float(), dim=-1)
    sim = q @ q.T
    target_sim = yn @ yn.T
    sm, dm = pair_masks(src)
    same_mse = masked_mse(sim, target_sim, sm)
    diff_mse = masked_mse(sim, target_sim, dm)
    if domain is None:
        pair_terms = [v for v in (same_mse, diff_mse) if v is not None]
        l_pair = sum(pair_terms) / len(pair_terms)
        l_people = l_pair.new_zeros(())
        l_temporal = l_pair.new_zeros(())
    else:
        model_mask, people_mask = domain_pair_masks(src, domain)
        model_mse = masked_mse(sim, target_sim, model_mask)
        people_mse = masked_mse(sim, target_sim, people_mask)
        temporal_mse = masked_mse(sim, target_sim, temporal_pair_mask(src, domain))
        l_pair = model_mse if model_mse is not None else l_res.new_zeros(())
        l_people = people_mse if people_mse is not None else l_res.new_zeros(())
        l_temporal = temporal_mse if temporal_mse is not None else l_res.new_zeros(())
    l_con = (supervised_contrastive(q, src, con_temperature) if con_w > 0
             else l_pair.new_zeros(()))
    l_curve, l_drift, _, _ = trajectory_losses(q, yn, seg, domain, latent, ref)
    loss = (res_w * l_res + pair_w * l_pair + diverse_w * l_people
            + temporal_w * l_temporal + curve_w * l_curve + drift_w * l_drift
            + con_w * l_con + recon_w * l_recon)
    return loss, {"l_res": l_res, "l_pair": l_pair, "l_people": l_people,
                  "l_temporal": l_temporal, "l_curve": l_curve, "l_drift": l_drift,
                  "l_recon": l_recon, "l_con": l_con,
                  "l_same": same_mse if same_mse is not None else l_pair.detach(),
                  "l_diff": diff_mse if diff_mse is not None else l_pair.detach(),
                  "raw_cos": (q * yn).sum(-1).mean(), "q": q, "y": yn}


def source_batches(src, rank, world, epoch, group=8, per_source=8, seed=2026):
    """Disjoint sources per rank; each batch has group sources × per_source frames."""
    rng = np.random.default_rng(seed + epoch)
    sources = np.unique(src)
    rng.shuffle(sources)
    local_sources = sources[rank::world]
    pools = {int(s): np.flatnonzero(src == s) for s in local_sources}
    batch_size = group * per_source
    # All ranks execute the same number of collectives even when source sizes differ.
    n_steps = max(1, math.ceil(len(src) / (world * batch_size)))
    batches, cursor = [], 0
    for _ in range(n_steps):
        if cursor + group > len(local_sources):
            rng.shuffle(local_sources)
            cursor = 0
        chosen = local_sources[cursor:cursor + group]
        cursor += group
        rows = []
        for s in chosen:
            pool = pools[int(s)]
            rows.extend(rng.choice(pool, size=per_source, replace=len(pool) < per_source))
        batches.append(np.asarray(rows, dtype=np.int64))
    return batches


def sampled_auc(pos, neg, seed=2026, cap=10000):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    rng = np.random.default_rng(seed)
    if len(pos) > cap:
        pos = rng.choice(pos, cap, replace=False)
    if len(neg) > cap:
        neg = rng.choice(neg, cap, replace=False)
    # Bound memory while retaining deterministic Monte-Carlo AUC.
    wins, ties, total = 0, 0, 0
    for start in range(0, len(pos), 100):
        p = pos[start:start + 100, None]
        wins += int((p > neg[None, :]).sum())
        ties += int((p == neg[None, :]).sum())
        total += len(p) * len(neg)
    return (wins + 0.5 * ties) / max(total, 1)


@torch.no_grad()
def evaluate(model, X, Y, src, device, batch=128, domain=None, diverse_w=0.2,
             temporal_w=0.0, seg=None, latent=None, ref=None,
             curve_w=0.0, drift_w=0.0):
    model.eval()
    if len(X) == 0:
        return {"n": 0, "raw_cos": float("nan"), "constant_cos": float("nan"),
                "residual_r2": float("nan"), "relative_mse": float("nan"),
                "pair_mse": float("inf"), "same_pair_mse": None,
                "diff_pair_mse": None, "auc": float("nan"),
                "same_mean": float("nan"), "diff_mean": float("nan"),
                "pred_target_std_ratio": float("nan"), "pair_pearson": float("nan")}
    residuals = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            residual, _ = model(x)
        residuals.append(residual.float())
    residual = torch.cat(residuals).to(device)
    raw = model.module if hasattr(model, "module") else model
    mu = raw.mu.to(device, torch.float32)
    # R² is measured on the unnormalised composed output. Thus a zero-residual
    # predictor has exactly R²=0; normalisation is only for the cosine geometry.
    composed = mu.unsqueeze(0) + residual
    q = F.normalize(composed, dim=-1)
    y = Y.to(device).float()
    src = src.to(device)
    yn = F.normalize(y, dim=-1)
    res_energy = (y - mu).pow(2).sum()
    r2 = 1.0 - (composed - y).pow(2).sum() / res_energy.clamp_min(1e-12)
    sim, tsim = q @ q.T, yn @ yn.T
    sm, dm = pair_masks(src)
    same_mse = masked_mse(sim, tsim, sm)
    diff_mse = masked_mse(sim, tsim, dm)
    pair_terms = [v for v in (same_mse, diff_mse) if v is not None]
    pair_mse = (sum(pair_terms) / len(pair_terms) if pair_terms
                else torch.tensor(float("inf"), device=device))
    model_mse = people_mse = temporal_mse = None
    model_mask = people_mask = temporal_mask = None
    if domain is not None:
        domain = domain.to(device)
        model_mask, people_mask = domain_pair_masks(src, domain)
        temporal_mask = temporal_pair_mask(src, domain)
        model_mse = masked_mse(sim, tsim, model_mask)
        people_mse = masked_mse(sim, tsim, people_mask)
        temporal_mse = masked_mse(sim, tsim, temporal_mask)
        if model_mse is not None:
            people_term = people_mse if people_mse is not None else pair_mse.new_zeros(())
            temporal_term = temporal_mse if temporal_mse is not None else pair_mse.new_zeros(())
            pair_mse = model_mse + diverse_w * people_term + temporal_w * temporal_term
    l_curve = l_drift = drift_pred = drift_target = None
    if ref is not None:
        ref = ref.to(device)
        if seg is not None:
            seg = seg.to(device)
        if latent is not None:
            latent = latent.to(device)
        l_curve, l_drift, drift_pred, drift_target = trajectory_losses(
            q, yn, seg, domain, latent, ref)
        pair_mse = pair_mse + curve_w * l_curve + drift_w * l_drift
    pos = sim[sm].cpu().numpy()
    neg = sim[dm].cpu().numpy()
    target_std = (y - mu).std(dim=0).mean()
    pred_std = residual.std(dim=0).mean()
    const = F.normalize(mu, dim=0)
    out = {
        "n": len(X), "raw_cos": float((q * yn).sum(-1).mean()),
        "constant_cos": float((yn * const).sum(-1).mean()),
        "residual_r2": float(r2), "relative_mse": float(1.0 - r2),
        "pair_mse": float(pair_mse),
        "same_pair_mse": float(same_mse) if same_mse is not None else None,
        "diff_pair_mse": float(diff_mse) if diff_mse is not None else None,
        "auc": sampled_auc(pos, neg),
        "same_mean": float(pos.mean()) if len(pos) else float("nan"),
        "diff_mean": float(neg.mean()) if len(neg) else float("nan"),
        "pred_target_std_ratio": float(pred_std / target_std.clamp_min(1e-12)),
    }
    if domain is not None:
        out.update({
            "cross_model_pair_mse": float(model_mse) if model_mse is not None else None,
            "cross_identity_gt_pair_mse": float(people_mse) if people_mse is not None else None,
            "cross_model_pairs": int(model_mask.sum()),
            "cross_identity_gt_pairs": int(people_mask.sum()),
            "temporal_pair_mse": float(temporal_mse) if temporal_mse is not None else None,
            "temporal_pairs": int(temporal_mask.sum()),
        })
    if ref is not None:
        out.update({"curve_mse": float(l_curve), "drift_mse": float(l_drift),
                    "drift_pred": float(drift_pred), "drift_target": float(drift_target)})
    sample = np.concatenate([pos[:20000], neg[:20000]])
    target_sample = np.concatenate([tsim[sm].cpu().numpy()[:20000],
                                    tsim[dm].cpu().numpy()[:20000]])
    if len(sample) > 1:
        out["pair_pearson"] = float(np.corrcoef(sample, target_sample)[0, 1])
    else:
        out["pair_pearson"] = float("nan")
    return out


@torch.no_grad()
def evaluate_reconstruction(model, X, device, mask_ratio, batch=128):
    raw = model.module if hasattr(model, "module") else model
    if not raw.recon_enabled or mask_ratio <= 0:
        return {}
    model.eval()
    masked_sum, all_sum, masked_count, total_count = 0.0, 0.0, 0, 0
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(device).float()
        generator = torch.Generator(device=device)
        generator.manual_seed(2026 + i)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, reconstructed, target, mask = model(
                x, mask_ratio=mask_ratio, generator=generator)
        token_mse = (reconstructed - target).pow(2).mean(dim=-1)
        masked_sum += token_mse[mask].double().sum().item()
        all_sum += token_mse.double().sum().item()
        masked_count += int(mask.sum())
        total_count += mask.numel()
    if not total_count:
        return {"recon_mse": float("nan"), "recon_all_mse": float("nan")}
    return {"recon_mse": masked_sum / max(1, masked_count),
            "recon_all_mse": all_sum / total_count}


def save_pack(model, opt, path, epoch, score, args):
    raw = model.module if hasattr(model, "module") else model
    pack = {"model": raw.state_dict(), "optimizer": opt.state_dict(),
            "arch": raw.arch, "epoch": int(epoch), "val_score": float(score),
            "args": vars(args)}
    tmp = path + ".tmp"
    torch.save(pack, tmp)
    os.replace(tmp, path)


def load_pack(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if model.recon_enabled:
        result = model.load_state_dict(sd["model"], strict=False)
        allowed = {k for k in model.state_dict() if k.startswith("recon_")}
        missing_non_recon = [k for k in result.missing_keys if k not in allowed]
        if missing_non_recon or result.unexpected_keys:
            raise RuntimeError(
                f"incompatible checkpoint: missing={missing_non_recon}, "
                f"unexpected={result.unexpected_keys}")
        sd["recon_initialized"] = [k for k in result.missing_keys if k in allowed]
    else:
        model.load_state_dict(sd["model"])
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(paths.CACHE_DIR, "lfp", "identity_perlatent"))
    ap.add_argument("--out", default=os.path.join(paths.OUTPUT_DIR, "identity_proxy"))
    ap.add_argument("--exp-name", default="identity_perlatent_residual_v1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64, help="frames per rank; divisible by 8")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pair-w", type=float, default=0.1)
    ap.add_argument("--diverse-w", type=float, default=0.2)
    ap.add_argument("--temporal-w", type=float, default=0.0)
    ap.add_argument("--curve-w", type=float, default=0.0)
    ap.add_argument("--drift-w", type=float, default=0.0)
    ap.add_argument("--trajectory-batch", action="store_true")
    ap.add_argument("--res-w", type=float, default=1.0)
    ap.add_argument("--con-w", type=float, default=0.0)
    ap.add_argument("--con-temperature", type=float, default=0.1)
    ap.add_argument("--recon-w", type=float, default=0.0)
    ap.add_argument("--mask-ratio", type=float, default=0.0)
    ap.add_argument("--recon-dim", type=int, default=0)
    ap.add_argument("--recon-depth", type=int, default=0)
    ap.add_argument("--recon-heads", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=2)
    ap.add_argument("--resume", default="")
    ap.add_argument("--resume-optimizer", action="store_true",
                    help="restore AdamW moments from the checkpoint when available")
    ap.add_argument("--constant-lr", action="store_true",
                    help="keep args.lr constant and disable cosine decay and restart warmup")
    ap.add_argument("--restart-warmup", type=int, default=0,
                    help="epochs to ramp from restart-lr after a long-schedule resume")
    ap.add_argument("--restart-lr", type=float, default=0.0,
                    help="initial LR for a warm restart; 0 uses 1% of the scheduled LR")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--no-swan", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.batch % 8:
        raise ValueError("batch must be divisible by 8 (8 sources × 8 frames)")
    if min(args.res_w, args.pair_w, args.diverse_w, args.temporal_w,
           args.curve_w, args.drift_w, args.con_w, args.recon_w) < 0:
        raise ValueError("loss weights must be nonnegative")
    if args.con_temperature <= 0:
        raise ValueError("con_temperature must be positive")
    if (args.res_w == args.pair_w == args.diverse_w == args.temporal_w
            == args.curve_w == args.drift_w == args.con_w == args.recon_w == 0):
        raise ValueError("at least one loss weight must be nonzero")
    if not 0 <= args.mask_ratio < 1:
        raise ValueError("require 0 <= mask_ratio < 1")
    if args.recon_w > 0 and args.mask_ratio == 0:
        raise ValueError("recon_w > 0 requires mask_ratio > 0")
    if args.mask_ratio > 0 and (args.recon_dim <= 0 or args.recon_depth <= 0):
        raise ValueError("masked reconstruction requires recon_dim/recon_depth > 0")
    if args.recon_dim > 0 and args.recon_depth > 0 and args.mask_ratio == 0:
        raise ValueError("a training decoder requires mask_ratio > 0")
    if args.recon_heads <= 0 or (args.recon_dim > 0
                                and args.recon_dim % args.recon_heads != 0):
        raise ValueError("recon_dim must be divisible by recon_heads")

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    torch.manual_seed(args.seed + rank)
    os.makedirs(args.out, exist_ok=True)

    def log(msg):
        if rank == 0:
            print(msg, flush=True)
            with open(os.path.join(args.out, "train.log"), "a") as f:
                f.write(msg + "\n")

    tr = torch.load(os.path.join(args.data, "train.pt"), map_location="cpu", weights_only=False)
    va = torch.load(os.path.join(args.data, "val.pt"), map_location="cpu", weights_only=False)
    te = torch.load(os.path.join(args.data, "test.pt"), map_location="cpu", weights_only=False)
    Xtr, Ytr, Str = tr["X"], tr["Y"].float(), tr["src"].numpy()
    Xva, Yva, Sva = va["X"], va["Y"].float(), va["src"]
    Dtr, Dva, Dte = tr.get("domain"), va.get("domain"), te.get("domain")
    Gtr, Gva, Gte = tr.get("seg"), va.get("seg"), te.get("seg")
    Ltr, Lva, Lte = tr.get("latent"), va.get("latent"), te.get("latent")
    Rtr, Rva, Rte = tr.get("R"), va.get("R"), te.get("R")
    if args.max_train:
        Xtr, Ytr, Str = Xtr[:args.max_train], Ytr[:args.max_train], Str[:args.max_train]
        if Dtr is not None:
            Dtr = Dtr[:args.max_train]
        if Gtr is not None:
            Gtr = Gtr[:args.max_train]
        if Ltr is not None:
            Ltr = Ltr[:args.max_train]
        if Rtr is not None:
            Rtr = Rtr[:args.max_train]
    if args.max_val:
        Xva, Yva, Sva = Xva[:args.max_val], Yva[:args.max_val], Sva[:args.max_val]
        if Dva is not None:
            Dva = Dva[:args.max_val]
        if Gva is not None:
            Gva = Gva[:args.max_val]
        if Lva is not None:
            Lva = Lva[:args.max_val]
        if Rva is not None:
            Rva = Rva[:args.max_val]
    mu = Ytr.mean(0)
    res_scale = (Ytr - mu).pow(2).mean().clamp_min(1e-12)

    model = IdentityLatentEncoder(recon_dim=args.recon_dim,
                                  recon_depth=args.recon_depth,
                                  recon_heads=args.recon_heads).to(device)
    model.set_stats(mu, res_scale)
    if args.resume:
        sd = load_pack(model, args.resume)
        log(f"resumed {args.resume} epoch={sd.get('epoch')}")
        if sd.get("recon_initialized"):
            log(f"initialized {len(sd['recon_initialized'])} new reconstruction tensors")
            if args.resume_optimizer:
                raise ValueError("cannot restore the old optimizer while initializing a new "
                                 "reconstruction decoder; restart with a fresh optimizer")
    if ddp:
        model = DDP(model, device_ids=[local], find_unused_parameters=False)
    raw = model.module if ddp else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    if args.resume and args.resume_optimizer:
        if "optimizer" not in sd:
            raise ValueError(f"resume checkpoint has no optimizer state: {args.resume}")
        opt.load_state_dict(sd["optimizer"])
        log("restored optimizer state")
    swan = None
    if rank == 0 and not args.no_swan:
        import swanlab
        swan = swanlab.init(project="factor_forcing", experiment_name=args.exp_name,
                            config=vars(args) | {"world": world, "arch": raw.arch})
    if rank == 0:
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(vars(args) | {"world": world, "arch": raw.arch,
                                    "n_train": len(Xtr), "n_val": len(Xva),
                                    "n_test": len(te["X"])}, f, indent=2)
        torch.save({"mu": mu, "res_scale": res_scale}, os.path.join(args.out, "stats.pt"))
    log(f"train {Xtr.shape} val {Xva.shape} test {te['X'].shape} "
        f"batch {args.batch}x{world} res_w {args.res_w} pair_w {args.pair_w} "
        f"diverse_w {args.diverse_w} temporal_w {args.temporal_w} "
        f"curve_w {args.curve_w} drift_w {args.drift_w} con_w {args.con_w} "
        f"recon_w {args.recon_w} mask {args.mask_ratio} params "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    best = float("inf")
    if rank == 0 and args.resume:
        # Checkpoint scores from another dataset/split are not comparable. Score
        # both the resumed weights and any existing best on the current full val.
        initial = evaluate(raw, Xva, Yva, Sva, device, domain=Dva, diverse_w=args.diverse_w, temporal_w=args.temporal_w, seg=Gva, latent=Lva, ref=Rva, curve_w=args.curve_w, drift_w=args.drift_w)
        best = float(initial["pair_mse"])
        log(f"resume candidate epoch={sd.get('epoch')} valPair {best:.8f} "
            f"valR2 {initial['residual_r2']:.5f} valAUC {initial['auc']:.5f}")
        best_path = os.path.join(args.out, "best.pt")
        previous_score = float("inf")
        previous_epoch = None
        if os.path.isfile(best_path) and os.path.abspath(args.resume) != os.path.abspath(best_path):
            previous_sd = torch.load(best_path, map_location="cpu",
                                     weights_only=False, mmap=True)
            previous_epoch = int(previous_sd.get("epoch", -1))
            previous_model = IdentityLatentEncoder(**previous_sd["arch"]).to(device)
            previous_model.load_state_dict(previous_sd["model"])
            previous_model.eval()
            del previous_sd
            previous = evaluate(previous_model, Xva, Yva, Sva, device,
                                domain=Dva, diverse_w=args.diverse_w, temporal_w=args.temporal_w, seg=Gva, latent=Lva, ref=Rva, curve_w=args.curve_w, drift_w=args.drift_w)
            previous_score = float(previous["pair_mse"])
            del previous_model
            log(f"existing best epoch={previous_epoch} valPair {previous_score:.8f} "
                f"valR2 {previous['residual_r2']:.5f} valAUC {previous['auc']:.5f}")
        if previous_score <= best:
            best = previous_score
            log(f"preserved existing best epoch={previous_epoch}")
        else:
            save_pack(model, opt, best_path,
                      int(sd.get("epoch", args.start_epoch - 1)), best, args)
    group = 4 if args.trajectory_batch else max(1, args.batch // 8)
    per_source = 60 if args.trajectory_batch else args.batch // group
    log(f"batch_protocol {group} sources x {per_source} frames per rank")
    for ep in range(args.start_epoch, args.epochs):
        if args.constant_lr:
            cur_lr = args.lr
        else:
            cur_lr = args.lr * min(1.0, (ep + 1) / 2) * 0.5 * (1 + math.cos(math.pi * ep / args.epochs))
            if args.restart_warmup > 0 and ep < args.start_epoch + args.restart_warmup:
                progress = (ep - args.start_epoch + 1) / args.restart_warmup
                floor = args.restart_lr if args.restart_lr > 0 else cur_lr * 0.01
                cur_lr = floor + (cur_lr - floor) * progress
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        batches = source_batches(Str, rank, world, ep, group=group,
                                 per_source=per_source, seed=args.seed)
        sums = torch.zeros(11, device=device)
        t0 = time.time()
        for it, rows in enumerate(batches):
            idx = torch.from_numpy(rows)
            x, y = Xtr[idx].to(device).float(), Ytr[idx].to(device)
            src = torch.from_numpy(Str[rows]).to(device)
            domain = Dtr[rows].to(device) if Dtr is not None else None
            seg_ids = Gtr[rows].to(device) if Gtr is not None else None
            latent_ids = Ltr[rows].to(device) if Ltr is not None else None
            refs = Rtr[rows].to(device) if Rtr is not None else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, m = loss_and_outputs(
                    model, x, y, src, args.pair_w, args.grad_ckpt,
                    mask_ratio=args.mask_ratio, recon_w=args.recon_w,
                    res_w=args.res_w, con_w=args.con_w,
                    con_temperature=args.con_temperature,
                    domain=domain, diverse_w=args.diverse_w,
                    temporal_w=args.temporal_w, seg=seg_ids,
                    latent=latent_ids, ref=refs,
                    curve_w=args.curve_w, drift_w=args.drift_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            vals = torch.stack([loss.detach(), m["l_res"].detach(), m["l_pair"].detach(),
                                m["l_people"].detach(), m["l_temporal"].detach(),
                                m["l_curve"].detach(), m["l_drift"].detach(),
                                m["l_con"].detach(), m["l_recon"].detach(),
                                m["raw_cos"].detach(), m["l_same"].detach()])
            if ddp:
                dist.all_reduce(vals)
                vals /= world
            sums += vals
            if rank == 0 and swan is not None:
                swan.log({"train_loss": float(vals[0]), "train_res": float(vals[1]),
                          "train_pair": float(vals[2]), "train_people": float(vals[3]),
                          "train_temporal": float(vals[4]), "train_curve": float(vals[5]),
                          "train_drift": float(vals[6]), "train_con": float(vals[7]),
                          "train_recon": float(vals[8]), "train_raw_cos": float(vals[9]),
                          "lr": cur_lr}, step=ep * len(batches) + it + 1)
        sums /= max(1, len(batches))

        if rank == 0:
            vm = evaluate(raw, Xva, Yva, Sva, device, domain=Dva,
                          diverse_w=args.diverse_w, temporal_w=args.temporal_w,
                          seg=Gva, latent=Lva, ref=Rva,
                          curve_w=args.curve_w, drift_w=args.drift_w)
            vm.update(evaluate_reconstruction(raw, Xva, device, args.mask_ratio))
            score = vm["pair_mse"]
            el = time.time() - t0
            recon_text = (f" valRecon {vm['recon_mse']:.5f}"
                          if "recon_mse" in vm else "")
            model_text = (f" valModel {vm['cross_model_pair_mse']:.6f} "
                          if vm.get("cross_model_pair_mse") is not None else "")
            people_text = (model_text +
                           f"valPeople {vm['cross_identity_gt_pair_mse']:.6f} "
                           f"valTemporal {vm['temporal_pair_mse']:.6f} "
                           f"valCurve {vm.get('curve_mse', float('nan')):.6f} "
                           f"valDrift {vm.get('drift_mse', float('nan')):.6f}"
                           if "cross_identity_gt_pair_mse" in vm else "")
            log(f"ep {ep} train {float(sums[0]):.5f} res {float(sums[1]):.5f} "
                f"pair {float(sums[2]):.5f} people {float(sums[3]):.5f} "
                f"temporal {float(sums[4]):.5f} curve {float(sums[5]):.5f} "
                f"drift {float(sums[6]):.5f} con {float(sums[7]):.5f} "
                f"recon {float(sums[8]):.5f} cos {float(sums[9]):.5f} | "
                f"valR2 {vm['residual_r2']:.5f} valAUC {vm['auc']:.5f} "
                f"valPair {score:.6f} valCos {vm['raw_cos']:.5f} "
                f"const {vm['constant_cos']:.5f} stdR {vm['pred_target_std_ratio']:.3f}"
                f"{recon_text}{people_text} {el:.1f}s peak "
                f"{torch.cuda.max_memory_allocated(device) / 2**30:.1f}G")
            if swan is not None:
                swan.log({f"val/{k}": v for k, v in vm.items() if v is not None}
                         | {"epoch_seconds": el}, step=ep)
            save_pack(model, opt, os.path.join(args.out, "last.pt"), ep, score, args)
            if ep % args.save_every == 0 or ep == args.epochs - 1:
                save_pack(model, opt, os.path.join(args.out, f"ckpt_ep{ep:04d}.pt"), ep, score, args)
            if score < best:
                best = score
                save_pack(model, opt, os.path.join(args.out, "best.pt"), ep, score, args)
        if ddp:
            dist.barrier()
            b = torch.tensor(best if rank == 0 else 0.0, device=device)
            dist.broadcast(b, 0)
            best = float(b)

    if rank == 0:
        sd = load_pack(raw, os.path.join(args.out, "best.pt"))
        tm = evaluate(raw, te["X"], te["Y"].float(), te["src"], device,
                      domain=Dte, diverse_w=args.diverse_w, temporal_w=args.temporal_w,
                      seg=Gte, latent=Lte, ref=Rte,
                      curve_w=args.curve_w, drift_w=args.drift_w)
        tm.update(evaluate_reconstruction(raw, te["X"], device, args.mask_ratio))
        with open(os.path.join(args.out, "test_metrics.json"), "w") as f:
            json.dump(tm, f, indent=2)
        log(f"TEST {json.dumps(tm, sort_keys=True)} best_epoch={sd.get('epoch')}")
        if swan is not None:
            swan.log({f"test/{k}": v for k, v in tm.items() if v is not None}, step=args.epochs)
            swan.finish()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
