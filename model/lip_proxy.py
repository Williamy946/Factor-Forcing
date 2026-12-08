"""Train a latent visual SyncNet with the exact 5-frame/1-embedding protocol."""
import argparse
import json
import math
import numpy as np
import os

import paths
import sys
import time

os.environ.setdefault("LM_DIM", "1024")
os.environ.setdefault("LM_DEPTH", "24")
os.environ.setdefault("LM_HEADS", "16")
os.environ.setdefault("LM_DEC_DIM", "384")
os.environ.setdefault("LM_DEC_DEPTH", "6")
os.environ.setdefault("LM_DEC_HEADS", "8")
os.environ.setdefault("LM_TUBE_T", "1")

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from model import lip_monitor as monitor
from model.lip_frames import FrameLatentEncoder

DATA = os.path.join(paths.DATA_DIR, "lfp", "sync_embeddings")
SPLIT = os.path.join(paths.DATA_DIR, "lfp", "split.json")
BACKbone = paths.LFP_BACKBONE
GT_LAT = os.path.join(paths.CACHE_DIR, "lfp", "gt_latents")
STUDENT_LAT = os.path.join(paths.CACHE_DIR, "lfp", "student_latents")
MONITOR_LAT = os.path.join(paths.CACHE_DIR, "lfp", "monitor_latents")
GT_LIP = paths.GT_SYNC
TEACHER_LIP = paths.TEACHER_LIP
ORIGINAL = paths.PAIRS
AVS = os.path.join(paths.DATA_DIR, "pairs_avspeech")
PANDA = os.path.join(paths.DATA_DIR, "pairs_panda")
DOMAINS = ("original", "avs", "panda")


def root_for(seg):
    if 10000 <= seg < 20000:
        return AVS
    if 20000 <= seg < 30000:
        return PANDA
    return ORIGINAL


def load_latents(seg):
    gt_cache = os.environ.get("GT_CACHE_ROOT", os.path.join(paths.CACHE_DIR, "lfp"))
    gt_candidates = [os.path.join(gt_cache, "gt_lat_cache", f"seg_{seg:05d}.pt"),
                     os.path.join(paths.EVAL_ROOT, "novel_cache",
                                  "gt_lat_cache", f"seg_{seg:05d}.pt")]
    new_gt_path = next((path for path in gt_candidates if os.path.exists(path)), None)
    if new_gt_path is not None:
        gt = torch.load(new_gt_path, map_location="cpu", weights_only=False).float()
        track_candidates = [os.path.join(gt_cache, "gt_lip_tracks", f"seg_{seg:05d}.pt"),
                            os.path.join(paths.CACHE_DIR, "novel_eval_cache",
                                         "gt_lip_tracks", f"seg_{seg:05d}.pt")]
        track_path = next((path for path in track_candidates if os.path.exists(path)), None)
        if track_path is None:
            raise FileNotFoundError(f"seg {seg} tight-lip track not found: {track_candidates}")
        gt_track = torch.load(track_path, map_location="cpu",
                              weights_only=False)["lip_track"].float().numpy()
        return {"gt": (gt, gt_track)}, ("gt",)
    root = root_for(seg)
    lat_dir = "latents_clean_v3_gradual" if root == ORIGINAL else "latents_20"
    teacher = torch.load(os.path.join(root, lat_dir, f"seg_{seg:05d}.pt"),
                         map_location="cpu", weights_only=False)["x0"] \
        .permute(1, 0, 2, 3).float()
    gt = torch.load(os.path.join(GT_LAT, f"seg_{seg:05d}.pt"),
                    map_location="cpu", weights_only=False).float()
    student_path = os.path.join(STUDENT_LAT, f"seg_{seg:05d}.pt")
    if not os.path.exists(student_path):
        student_path = os.path.join(MONITOR_LAT, f"seg_{seg:05d}.pt")
    student = torch.load(student_path, map_location="cpu",
                         weights_only=False)["student"].float()
    gt_track_path = os.path.join(GT_LIP, f"seg_{seg:05d}.pt")
    if not os.path.exists(gt_track_path):
        gt_track_path = os.path.join(GT_SYNC, f"seg_{seg:05d}.pt")
    gt_track = torch.load(gt_track_path, map_location="cpu",
                          weights_only=False)["lip_track"].float().numpy()
    teacher_track = torch.load(
        os.path.join(TEACHER_LIP, f"seg_{seg:05d}.pt"),
        map_location="cpu", weights_only=False)["lip_track"].float().numpy()
    if teacher_track.shape[0] == 81:
        teacher_track = teacher_track[1:]
    return {"gt": (gt, gt_track), "teacher": (teacher, teacher_track),
            "student": (student, teacher_track)}, ("gt", "teacher", "student")


def augment_latent_track(z, track, variant, seg):
    if variant == "reverse":
        return z.flip(0), np.flip(track, 0).copy()
    if variant == "shuffle":
        order = torch.randperm(5, generator=torch.Generator().manual_seed(seg + 7)).tolist()
        z = z.view(5, 4, *z.shape[1:])[order].reshape(20, *z.shape[1:])
        track = track.reshape(5, 16, 3)[order].reshape(80, 3)
        return z, track
    if variant == "freeze":
        return z[[0] * 20], np.repeat(track[:1], 80, axis=0)
    if variant == "shift+1":
        return torch.roll(z, 1, 0), np.roll(track, 4, axis=0)
    if variant == "shift-1":
        return torch.roll(z, -1, 0), np.roll(track, -4, axis=0)
    return z, track


class SyncDataset(Dataset):
    def __init__(self, segments, roots=None):
        self.segments = segments
        self.roots = roots or os.environ.get("SYNC_DATA_ROOTS", DATA).split(",")

    def __len__(self):
        return len(self.segments)

    def _pack_path(self, item):
        if isinstance(item, (tuple, list)):
            root, seg = item
            return os.path.join(root, f"seg_{seg:05d}.pt"), seg
        gt_cache = os.environ.get("GT_CACHE_ROOT", os.path.join(paths.CACHE_DIR, "lfp"))
        path = os.path.join(gt_cache, "syncnet_embedding_data_v1", f"seg_{item:05d}.pt")
        if os.path.exists(path):
            return path, item
        for root in self.roots:
            path = os.path.join(root, f"seg_{item:05d}.pt")
            if os.path.exists(path):
                return path, item
        raise FileNotFoundError(f"seg {item} not found in {self.roots}")

    def __getitem__(self, index):
        item = self.segments[index]
        path, seg = self._pack_path(item)
        pack = torch.load(path, map_location="cpu", weights_only=False)
        latents, available = load_latents(seg)
        variant = pack.get("augment")
        if variant:
            for name in latents:
                latents[name] = augment_latent_track(
                    latents[name][0], latents[name][1], variant, seg)
        crops = []
        for name in ("gt", "teacher", "student"):
            if name in latents:
                z, track = latents[name]
                crop = monitor.crop_windows(z, track)
                if crop is None:
                    raise ValueError(f"seg {seg} invalid {name} crop")
                crops.append(crop)
            else:
                crops.append(torch.zeros(5, 4, 16, 32, 40, dtype=torch.bfloat16))
        domain_name = "avs" if pack["domain"] == "avspeech" else pack["domain"]
        domain = DOMAINS.index(domain_name)
        visual = pack["visual"]
        gt_visual = visual["gt"]
        visual = {name: visual.get(name, torch.zeros_like(gt_visual))
                  for name in ("gt", "teacher", "student")}
        audio = pack["audio"]
        nwin = audio.shape[0]
        if nwin < 1 or nwin > 120:
            raise ValueError(f"seg {seg} invalid SyncNet window count {nwin}")
        mask = torch.ones(nwin, dtype=torch.float32)
        if nwin < 120:
            pad = 120 - nwin
            visual = {name: F.pad(value, (0, 0, 0, pad))
                      for name, value in visual.items()}
            audio = F.pad(audio, (0, 0, 0, pad))
            mask = F.pad(mask, (0, pad))
        available = torch.tensor([name in available for name in ("gt", "teacher", "student")],
                                 dtype=torch.bool)
        return {"x": torch.stack(crops), "y": visual, "audio": audio,
                "mask": mask, "domain": domain, "seg": seg, "available": available,
                "y_order": ("gt", "teacher", "student")}


def collate(batch):
    order = batch[0]["y_order"]
    return {"x": torch.stack([b["x"] for b in batch]),
            "y": torch.stack([torch.stack([b["y"][name] for name in order])
                              for b in batch]),
            "audio": torch.stack([b["audio"] for b in batch]),
            "mask": torch.stack([b["mask"] for b in batch]),
            "available": torch.stack([b["available"] for b in batch]),
            "domain": torch.tensor([b["domain"] for b in batch]),
            "seg": torch.tensor([b["seg"] for b in batch])}


class LatentSyncNetVisual(nn.Module):
    def __init__(self, ckpt, freeze=True, depth=2):
        super().__init__()
        self.freeze = freeze
        self.backbone = FrameLatentEncoder()
        if ckpt:
            # Only a pretrained initialisation: loading a trained SyncNet
            # checkpoint below overwrites every backbone tensor anyway.
            if os.path.exists(ckpt):
                sd = torch.load(ckpt, map_location="cpu", weights_only=False)
                self.backbone.load_state_dict(sd["model"])
            else:
                print(f"[lfp-backbone] {ckpt} not found; starting from random "
                      f"init (fine when a trained checkpoint is loaded next)",
                      flush=True)
        self.backbone.requires_grad_(not freeze)
        dim = 768
        self.time_pos = nn.Parameter(torch.randn(1, 120, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            dim, 12, 2048, dropout=0.1, activation="gelu",
            batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, depth)
        self.out_norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 1024)
        pos = (torch.arange(120, dtype=torch.float32) + 2) / 6.25
        self.register_buffer("lo", pos.floor().long().clamp(max=19), persistent=False)
        self.register_buffer("hi", pos.ceil().long().clamp(max=19), persistent=False)
        self.register_buffer("frac", (pos - pos.floor()).view(1, 120, 1),
                             persistent=False)

    def forward(self, x):
        # Leading dimensions before C/H/W are batch/window dimensions. T=20 is
        # exactly the original 120-window path; prefixes use the same
        # interpolation rule and the corresponding positional embeddings.
        b = x.shape[0]
        frames = 1
        for size in x.shape[1:-3]:
            frames *= size
        windows = 6 * frames
        xf = x.reshape(b * frames, 16, 32, 40).to(self.backbone.embed.weight.dtype)
        if self.freeze:
            self.backbone.eval()
            with torch.no_grad():
                feat = self.backbone.encode_frames(xf)
        else:
            # Frozen-arm gradients target only the latent input, so activation
            # checkpointing is safe and keeps the large ViT out of peak memory.
            feat = self.backbone.encode_frames(xf, ckpt=True)
        feat = feat.view(b, frames, 768)
        pos = (torch.arange(windows, dtype=torch.float32, device=x.device) + 2) / 6.25
        lo = pos.floor().long().clamp(max=frames - 1)
        hi = pos.ceil().long().clamp(max=frames - 1)
        frac = (pos - pos.floor()).view(1, windows, 1)
        feat = feat[:, lo] * (1 - frac) + feat[:, hi] * frac
        feat = feat.to(self.time_pos.dtype)
        h = self.temporal(feat + self.time_pos[:, :windows])
        return self.out(self.out_norm(h)).float()


def offset_curves(visual, audio, mask=None, vshift=15):
    if visual.dim() == 4 and audio.dim() == 3:
        audio = audio.unsqueeze(1).expand(-1, visual.shape[1], -1, -1)
        if mask is not None:
            mask = mask.unsqueeze(1).expand(-1, visual.shape[1], -1)
    lead = visual.shape[:-2]
    v = visual.reshape(-1, visual.shape[-2], visual.shape[-1])
    a = audio.reshape(-1, audio.shape[-2], audio.shape[-1])
    padded = F.pad(a, (0, 0, vshift, vshift))
    curves = []
    for i in range(v.shape[1]):
        curves.append(F.pairwise_distance(
            v[:, i:i + 1].expand(-1, 2 * vshift + 1, -1),
            padded[:, i:i + 2 * vshift + 1], p=2))
    stacked = torch.stack(curves, 1)
    if mask is not None:
        weights = mask.reshape(-1, mask.shape[-1], 1).to(stacked.dtype)
        stacked = (stacked * weights).sum(1) / weights.sum(1).clamp_min(1)
    else:
        stacked = stacked.mean(1)
    return stacked.reshape(*lead, 2 * vshift + 1)


def masked_mean(x, mask):
    if mask.dim() == 2 and x.dim() >= 3 and x.shape[1] == 3:
        mask = mask.unsqueeze(1).expand(-1, x.shape[1], -1)
    weights = mask.to(x.dtype)
    while weights.dim() < x.dim():
        weights = weights.unsqueeze(-1)
    return (x * weights).sum() / weights.sum().clamp_min(1)


def sync_stats(curves, vshift=15):
    minimum, index = curves.min(dim=-1)
    return torch.median(curves, dim=-1).values - minimum, minimum, vshift - index


def losses(pred, target, audio, mask, contrastive=False, no_embed=False,
           contrast_margin=0.5, contrast_w=1.0, available=None):
    target = target.float()
    audio = audio.float()
    embed = masked_mean(
        F.smooth_l1_loss(pred, target, reduction="none").mean(-1), mask)
    cosine = masked_mean(1 - F.cosine_similarity(pred, target, dim=-1), mask)
    norm = masked_mean(F.smooth_l1_loss(
        pred.norm(dim=-1), target.norm(dim=-1), reduction="none"), mask)
    pred_curves = offset_curves(pred, audio, mask)
    with torch.no_grad():
        target_curves = offset_curves(target, audio, mask)
    offset = F.smooth_l1_loss(pred_curves, target_curves)
    pc, pd, _ = sync_stats(pred_curves)
    with torch.no_grad():
        tc, td, _ = sync_stats(target_curves)
    sync = F.huber_loss(pc, tc) + F.huber_loss(pd, td)
    rank = F.relu(0.1 + pd[:, 1] - pd[:, 2]).mean()
    total = offset + 0.1 * sync + 0.2 * rank
    if not no_embed:
        total = total + 0.5 * (embed + 0.1 * cosine + 0.05 * norm)
    contrast = torch.zeros((), device=pred.device)
    if contrastive:
        best = target_curves.argmin(dim=-1, keepdim=True)
        pos = pred_curves.gather(-1, best).squeeze(-1)
        positive_mask = torch.zeros_like(pred_curves, dtype=torch.bool)
        positive_mask.scatter_(-1, best, True)
        neg = pred_curves.masked_fill(positive_mask, float("inf")).min(dim=-1).values
        contrast = F.relu(contrast_margin + pos - neg).mean()
        total = total + contrast_w * contrast
    if available is not None:
        total = total * available.to(total.dtype)
    total = total.mean()
    return total, {"embed": embed.detach(), "cosine": cosine.detach(),
                   "norm": norm.detach(), "offset": offset.detach(),
                   "sync": sync.detach(), "rank": rank.detach(),
                   "contrast": contrast.detach()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sums = {}
    counts = {}
    for batch in loader:
        x = batch["x"].to(device).float()
        y = batch["y"].to(device).float()
        audio = batch["audio"].to(device).float()
        mask = batch["mask"].to(device).float()[0].unsqueeze(0).expand(3, -1)
        domain = int(batch["domain"])
        bs = x.shape[0]
        pred = model(x.reshape(bs * 3, 20, 16, 32, 40)).view(bs, 3, 120, 1024)[0]
        target = y[0]
        audio = audio[0]
        pc = offset_curves(pred, audio, mask)
        tc = offset_curves(target, audio, mask)
        pconf, pdist, poff = sync_stats(pc)
        tconf, tdist, toff = sync_stats(tc)
        xc = pc - pc.mean(dim=1, keepdim=True)
        yc = tc - tc.mean(dim=1, keepdim=True)
        pearson = ((xc * yc).sum(1) /
                   (xc.norm(dim=1) * yc.norm(dim=1) + 1e-8)).clamp(-1, 1)
        pred_mean = masked_mean(pred.mean(-1), mask)
        target_mean = masked_mean(target.mean(-1), mask)
        pred_var = masked_mean((pred - pred_mean).pow(2).mean(-1), mask)
        target_var = masked_mean((target - target_mean).pow(2).mean(-1), mask)
        values = {
            "emb_mse": masked_mean((pred - target).pow(2).mean(-1), mask).item(),
            "cosine": masked_mean(F.cosine_similarity(pred, target, dim=-1), mask).item(),
            "norm_ratio": masked_mean(
                pred.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-8), mask).item(),
            "var_ratio": (pred_var / target_var.clamp_min(1e-8)).item(),
            "offset_p": pearson.mean().item(),
            "conf_mae": (pconf - tconf).abs().mean().item(),
            "dist_mae": (pdist - tdist).abs().mean().item(),
            "offset_mae": (poff.float() - toff.float()).abs().mean().item(),
            "offset_pm1": ((poff - toff).abs() <= 1).float().mean().item(),
            "r1": (pdist[2] > pdist[1]).float().item(),
        }
        for key, value in values.items():
            sums[(domain, key)] = sums.get((domain, key), 0.0) + value
        counts[domain] = counts.get(domain, 0) + 1
    if dist.is_initialized():
        for domain in range(3):
            count_tensor = torch.tensor([counts.get(domain, 0)], device=device)
            dist.all_reduce(count_tensor)
            counts[domain] = int(count_tensor[0])
            for key in values:
                t = torch.tensor([sums.get((domain, key), 0.0)], device=device)
                dist.all_reduce(t)
                sums[(domain, key)] = float(t[0])
    result = {}
    for domain in range(3):
        if counts.get(domain):
            result[DOMAINS[domain]] = {
                key: sums[(domain, key)] / counts[domain] for key in values}
    if result:
        result["all"] = {
            key: sum(result[d][key] * counts[i] for i, d in enumerate(DOMAINS)
                     if d in result) / sum(counts.values()) for key in values}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--log-iters", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(paths.OUTPUT_DIR, "lip_proxy"))
    ap.add_argument("--exp-name", default="latent_syncnet_v1")
    ap.add_argument("--unfreeze", action="store_true")
    ap.add_argument("--contrastive", action="store_true")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--contrast-margin", type=float, default=0.5)
    ap.add_argument("--contrast-w", type=float, default=1.0)
    ap.add_argument("--aug-dirs", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--random-init", action="store_true",
                    help="skip the per-frame backbone checkpoint for a true from-scratch run")
    ap.add_argument("--constant-lr", action="store_true")
    ap.add_argument("--gt-cache", default=os.path.join(paths.CACHE_DIR, "lfp"))
    ap.add_argument("--include-gt-cache", action="store_true")
    ap.add_argument("--gt-cache-limit", type=int, default=0)
    ap.add_argument("--eval-segments-file", default="")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    assert args.batch > 0 and args.accum > 0
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    torch.manual_seed(42 + rank)
    split = json.load(open(SPLIT))
    base_segments = split["train"][:args.limit] if args.limit else split["train"]
    train_segments = list(base_segments)
    os.environ["GT_CACHE_ROOT"] = args.gt_cache
    if args.include_gt_cache:
        manifest = json.load(open(os.path.join(args.gt_cache, "dataset_manifest.json")))
        existing = set(train_segments)
        additions = [int(row["global_seg"]) for row in manifest["rows"]
                     if int(row["global_seg"]) not in existing]
        if args.gt_cache_limit:
            additions = additions[:args.gt_cache_limit]
        train_segments.extend(additions)
        if rank == 0:
            print(f"[data] GT cache {args.gt_cache}: {len(additions)}", flush=True)
    for aug_dir in filter(None, args.aug_dirs.split(",")):
        available = [seg for seg in base_segments
                     if os.path.exists(os.path.join(aug_dir, f"seg_{seg:05d}.pt"))]
        train_segments.extend((aug_dir, seg) for seg in available)
        if rank == 0:
            print(f"[data] augment {aug_dir}: {len(available)}/{len(base_segments)}",
                  flush=True)
    ds = SyncDataset(train_segments)
    if args.eval_segments_file:
        eval_manifest = json.load(open(args.eval_segments_file))
        val_segments = eval_manifest.get("segments", eval_manifest.get("rows"))
        val_segments = [int(row["global_seg"]) if isinstance(row, dict) else int(row)
                        for row in val_segments]
    else:
        val_segments = split["val"]
    val_ds = SyncDataset(val_segments)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False)
    loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=2,
                        collate_fn=collate, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler,
                            num_workers=2, collate_fn=collate, pin_memory=True,
                            drop_last=False)
    backbone_ckpt = "" if args.random_init else BACKbone
    model = LatentSyncNetVisual(backbone_ckpt, freeze=not args.unfreeze).to(device)
    start_epoch = 0
    if args.resume:
        if args.random_init:
            raise ValueError("--random-init and --resume are mutually exclusive")
        resume_sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_sd["model"])
        start_epoch = int(resume_sd.get("epoch", -1)) + 1
        print(f"[r{rank}] resumed {args.resume} start_epoch={start_epoch}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.unfreeze:
        backbone_params = set(model.backbone.parameters())
        head_params = [p for p in params if p not in backbone_params]
        param_groups = [{"params": list(backbone_params), "lr": args.backbone_lr},
                        {"params": head_params, "lr": args.lr}]
    else:
        param_groups = [{"params": params, "lr": args.lr}]
    model = DDP(model, device_ids=[local], find_unused_parameters=True)
    opt = torch.optim.AdamW(param_groups, betas=(0.0, 0.999), weight_decay=0.01)
    steps_per_epoch = max(1, len(train_segments) // (world * args.batch * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = min(200, max(1, total_steps // 10))
    def lr_lambda(step):
        if args.constant_lr:
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    swan = None
    if rank == 0:
        import swanlab
        swan = swanlab.init(project="factor_forcing",
                            experiment_name=args.exp_name,
                            config=vars(args) | {"world": world,
                                                 "train_segments": len(train_segments),
                                                 "val_segments": len(split["val"])})
    os.makedirs(args.out, exist_ok=True)
    print(f"[r{rank}] train={len(train_segments)} val={len(split['val'])} "
          f"params={sum(p.numel() for p in params)/1e6:.2f}M "
          f"steps/epoch={steps_per_epoch}", flush=True)
    if args.eval_only:
        metrics = evaluate(model, val_loader, device)
        if rank == 0:
            print(f"[eval-only] {json.dumps(metrics)}", flush=True)
            with open(os.path.join(args.out, "eval_metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
        dist.destroy_process_group()
        return
    global_step = start_epoch * steps_per_epoch
    initial_step = global_step
    t0 = time.time()
    for epoch in range(start_epoch, start_epoch + args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        accum_logs = {}
        for micro, batch in enumerate(loader, 1):
            x = batch["x"].to(device).float()
            y = batch["y"].to(device).float()
            audio = batch["audio"].to(device).float()
            mask = batch["mask"].to(device).float()
            bs = x.shape[0]
            x = x.reshape(bs * 3, 20, 16, 32, 40)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x).view(bs, 3, 120, 1024)
            loss, logs = losses(pred, y, audio, mask,
                                contrastive=args.contrastive, no_embed=args.no_embed,
                                contrast_margin=args.contrast_margin,
                                contrast_w=args.contrast_w,
                                available=batch["available"].to(device))
            (loss / args.accum).backward()
            for key, value in logs.items():
                accum_logs[key] = accum_logs.get(key, 0.0) + float(value)
            accum_logs["loss"] = accum_logs.get("loss", 0.0) + float(loss)
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if rank == 0 and global_step % args.log_iters == 0:
                    msg = {key: value / args.accum for key, value in accum_logs.items()}
                    msg.update(lr=opt.param_groups[0]["lr"],
                               sps=(global_step - initial_step) / (time.time() - t0))
                    swan.log(msg, step=global_step)
                    print(f"[train] ep {epoch} step {global_step}/{(start_epoch + args.epochs) * steps_per_epoch} "
                          + " ".join(f"{k} {v:.5f}" for k, v in msg.items()), flush=True)
                accum_logs = {}
        metrics = evaluate(model, val_loader, device)
        if rank == 0:
            print(f"[val] ep {epoch} {json.dumps(metrics)}", flush=True)
            flat = {}
            for domain, values in metrics.items():
                for key, value in values.items():
                    flat[f"{domain}/{key}"] = value
            swan.log(flat, step=global_step)
            pack = {"model": model.module.state_dict(), "epoch": epoch,
                    "backbone": BACKbone, "freeze": not args.unfreeze,
                    "protocol": "5 pixel frames -> one raw 1024D embedding; 120 windows"}
            torch.save(pack, os.path.join(args.out, f"ckpt_ep{epoch:04d}.pt"))
            print(f"saved ckpt_ep{epoch:04d}.pt", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
