"""Frozen latent-SyncNet arm for warmup.

The student continuation latent is cropped with the configured tight-lip track.
Raw pixel-SyncNet GT visual embeddings from the source video and shared audio
embeddings supervise both the embedding space and the audio/offset distance curve.
The optional Teacher rank uses a cached Teacher label only in the legacy path;
GT-only on-policy disables it. No VAE decoding is performed and all encoder
parameters remain frozen; gradients flow only to the student latent.
"""
import os
import paths

import torch
import torch.nn.functional as F

from model import lip_monitor as M
from model import lip_proxy as T

SYNCNET_EMBEDDING_DIR = os.environ.get(
    "SYNCNET_EMBEDDING_DIR", "{SYNCNET_EMBEDDING_DIR}")


class LatentSyncNetArm:
    def __init__(self, device, ckpt, mode="embedding", contrast_margin=0.5,
                 contrast_weight=1.0, lip_track_dir=None, gt_sync_dir=None,
                 use_teacher_rank=True):
        self.device = torch.device(device)
        self.mode = mode
        self.contrast_margin = float(contrast_margin)
        self.contrast_weight = float(contrast_weight)
        self.lip_track_dir = lip_track_dir or paths.TEACHER_LIP
        self.gt_sync_dir = gt_sync_dir or paths.GT_SYNC
        self.use_teacher_rank = bool(use_teacher_rank)
        self.model = T.LatentSyncNetVisual(T.BACKbone, freeze=False).to(self.device)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd["model"])
        self.model.to(torch.bfloat16).eval().requires_grad_(False)
        self._packs = {}
        self._tracks = {}
        print(f"[latent-syncnet] loaded {ckpt} mode={mode} "
              f"lip_track_dir={self.lip_track_dir} "
              f"use_teacher_rank={self.use_teacher_rank}", flush=True)

    def _pack(self, seg):
        if seg not in self._packs:
            path = f"{SYNCNET_EMBEDDING_DIR}/seg_{seg:05d}.pt"
            pack = torch.load(path, map_location="cpu", weights_only=False)
            gt_path = os.path.join(self.gt_sync_dir, f"seg_{seg:05d}.pt")
            gt_pack = torch.load(gt_path, map_location="cpu", weights_only=False)
            pack["visual"]["gt"] = gt_pack["visual"]["gt"]
            pack["metrics"]["gt"] = gt_pack["metrics"]["gt"]
            nwin = int(pack["sync_windows"])
            audio = pack["audio"].float()
            visual = {k: v.float() for k, v in pack["visual"].items()}
            mask = torch.ones(120, dtype=torch.float32)
            if nwin < 120:
                pad = 120 - nwin
                audio = F.pad(audio, (0, 0, 0, pad))
                visual = {k: F.pad(v, (0, 0, 0, pad)) for k, v in visual.items()}
                mask[nwin:] = 0
            self._packs[seg] = (audio[:120].to(self.device),
                                {k: v[:120].to(self.device) for k, v in visual.items()},
                                mask.to(self.device))
        return self._packs[seg]

    def _track(self, seg):
        if seg not in self._tracks:
            path = os.path.join(self.lip_track_dir, f"seg_{seg:05d}.pt")
            pack = torch.load(path, map_location="cpu", weights_only=False)
            if not pack.get("valid", True):
                self._tracks[seg] = None
                return None
            track = pack["lip_track"].float()
            if track.shape[0] == 81:
                track = track[1:]
            if track.shape != (80, 3):
                raise ValueError(f"seg {seg}: invalid lip track {tuple(track.shape)}")
            self._tracks[seg] = track.numpy()
        return self._tracks[seg]

    def lip_mask(self, pred_content, segs, pad=3):
        """Mask matching crop_windows, with configurable latent padding."""
        mask = torch.zeros_like(pred_content, dtype=torch.float32)
        for b, seg in enumerate(segs):
            track = self._track(int(seg))
            if track is None:
                continue
            for w in range(pred_content.shape[1] // 4):
                sub = track[16 * w:16 * w + 16]
                cx, cy, size = sub[:, 0] / 8, sub[:, 1] / 8, sub[:, 2] / 8
                x0 = max(0, int((cx - size / 2).min()) - pad)
                x1 = min(104, int((cx + size / 2).max()) + 1 + pad)
                y0 = max(0, int((cy - size / 2).min()) - pad)
                y1 = min(60, int((cy + size / 2).max()) + 1 + pad)
                mask[b, 4 * w:4 * w + 4, :, y0:y1, x0:x1] = 1.0
        return mask

    def losses(self, pred_content, segs):
        total = None
        logs = {}
        used = 0
        for z, seg in zip(pred_content, segs):
            seg = int(seg)
            pack_path = f"{SYNCNET_EMBEDDING_DIR}/seg_{seg:05d}.pt"
            track_path = os.path.join(self.lip_track_dir, f"seg_{seg:05d}.pt")
            if not (os.path.exists(pack_path) and os.path.exists(track_path)):
                continue
            audio, visual, mask = self._pack(seg)
            track = self._track(seg)
            if track is None:
                continue
            crop = M.crop_windows(
                z.float(), track, n_win=z.shape[0] // 4)
            if crop is None:
                continue
            pred = self.model(crop.unsqueeze(0)).float()
            nwin = pred.shape[1]
            target = visual["gt"][:nwin].unsqueeze(0)
            audio = audio[:nwin].unsqueeze(0)
            mask_b = mask[:nwin].unsqueeze(0)
            embed = T.masked_mean(
                F.smooth_l1_loss(pred, target, reduction="none").mean(-1), mask_b)
            cosine = T.masked_mean(1 - F.cosine_similarity(pred, target, dim=-1), mask_b)
            norm = T.masked_mean(F.smooth_l1_loss(
                pred.norm(dim=-1), target.norm(dim=-1), reduction="none"), mask_b)
            pred_curves = T.offset_curves(pred, audio, mask_b)
            with torch.no_grad():
                target_curves = T.offset_curves(target, audio, mask_b)
                teacher_curves = (T.offset_curves(
                    visual["teacher"][:nwin].unsqueeze(0), audio, mask_b)
                    if self.use_teacher_rank else None)
            offset = F.smooth_l1_loss(pred_curves, target_curves)
            pconf, pdist, poff = T.sync_stats(pred_curves)
            tconf, tdist, toff = T.sync_stats(target_curves)
            sync = F.huber_loss(pconf, tconf) + F.huber_loss(pdist, tdist)
            rank = (torch.zeros((), device=self.device) if teacher_curves is None
                    else F.relu(0.1 + pdist - T.sync_stats(teacher_curves)[1]).mean())
            loss = 0.1 * sync + 0.2 * rank
            contrast = torch.zeros((), device=self.device)
            if self.mode == "direct_av":
                # Optimize student visual embeddings directly against the audio,
                # using the GT only to calibrate the correct AV offset.
                offset_idx = (15 - toff).round().long().clamp(0, 30)
                negative = (torch.arange(31, device=pred_curves.device) != offset_idx
                            ).view(1, 1, 31)
                pos = (pred_curves * (~negative)).sum(-1)
                neg = pred_curves.masked_fill(negative, float("inf")).min(dim=-1).values
                loss = pos.mean() + F.relu(self.contrast_margin + pos - neg).mean()
                contrast = loss.detach()
            elif self.mode == "contrastive":
                best = target_curves.argmin(dim=-1, keepdim=True)
                pos = pred_curves.gather(-1, best).squeeze(-1)
                positive = torch.zeros_like(pred_curves, dtype=torch.bool)
                positive.scatter_(-1, best, True)
                neg = pred_curves.masked_fill(positive, float("inf")).min(dim=-1).values
                contrast = F.relu(self.contrast_margin + pos - neg).mean()
                loss = loss + self.contrast_weight * contrast
            elif self.mode == "embedding":
                loss = loss + 0.5 * (embed + 0.1 * cosine + 0.05 * norm)
            else:
                raise ValueError(f"unknown latent SyncNet mode: {self.mode}")
            total = loss if total is None else total + loss
            used += 1
            values = {"sync_total": loss, "sync_offset": offset, "sync_embed": embed,
                      "sync_conf": pconf.mean(), "sync_dist": pdist.mean(),
                      "sync_target_conf": tconf.mean(), "sync_target_dist": tdist.mean(),
                      "sync_offset_error": (poff.float() - toff.float()).abs().mean(),
                      "sync_rank": rank, "sync_contrast": contrast}
            for key, value in values.items():
                logs[key] = logs.get(key, 0.0) + float(value.detach())
        if total is not None:
            total = total / used
            logs = {key: value / used for key, value in logs.items()}
        return total, logs
