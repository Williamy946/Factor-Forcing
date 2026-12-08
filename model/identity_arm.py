"""Frozen per-latent identity arm for warmup.

Student latents are cropped with the configured Teacher or source-video GT
per-frame face track and encoded by the residual identity ViT. GT supervision
is the original GT pixel ArcFace target directly (never a Teacher embedding).
"""
import math
import os
import paths

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.identity_eval import latent_crop, validate_cache
from model.identity_proxy import IdentityLatentEncoder

GT_ID = paths.GT_IDENTITY
TEACHER_ID = paths.TEACHER_IDENTITY


class LatentIdentityArm:
    def __init__(self, device, ckpt, teacher_track_dir=TEACHER_ID,
                 gt_track_dir=GT_ID, absolute_weight=1.0,
                 relative_weight=1.0, absolute_delta=0.05, allow_empty=False):
        self.device = torch.device(device)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model = IdentityLatentEncoder(**sd["arch"]).to(self.device)
        self.model.load_state_dict(sd["model"])
        self.model.to(torch.bfloat16).eval().requires_grad_(False)
        self.teacher_track_dir = teacher_track_dir
        self.gt_track_dir = gt_track_dir
        self.absolute_weight = float(absolute_weight)
        self.relative_weight = float(relative_weight)
        self.absolute_delta = float(absolute_delta)
        self._cache = {}
        self.available = {int(f[4:-3]) for f in os.listdir(gt_track_dir)
                          if f.startswith("seg_") and f.endswith(".pt")}
        if teacher_track_dir:
            self.available &= {int(f[4:-3]) for f in os.listdir(teacher_track_dir)
                               if f.startswith("seg_") and f.endswith(".pt")}
        if not self.available and not allow_empty:
            raise ValueError("no usable identity tracks")
        print(f"[latent-identity] ckpt={ckpt} epoch={sd.get('epoch')} "
              f"tracks={len(self.available)} crop_source="
              f"{'teacher' if teacher_track_dir else 'gt'} "
              f"absolute_weight={absolute_weight} "
              f"relative_weight={relative_weight}", flush=True)

    def _seg(self, seg):
        if seg in self._cache:
            return self._cache[seg]
        gp = os.path.join(self.gt_track_dir, f"seg_{seg:05d}.pt")
        gt = torch.load(gp, map_location="cpu", weights_only=False)
        if gt["emb_pl"].shape != (20, 512) or gt["valid"].shape != (20,):
            raise ValueError(f"bad GT identity cache for seg {seg}")
        if self.teacher_track_dir:
            tp = os.path.join(self.teacher_track_dir, f"seg_{seg:05d}.pt")
            teacher = torch.load(tp, map_location="cpu", weights_only=False)
            validate_cache(seg, "teacher", teacher)
            valid = gt["valid"] & teacher["valid"]
            boxes = teacher["boxes_pl"]
        else:
            valid = gt["valid"]
            boxes = gt["boxes_pl"]
        ref = gt["emb_px"][0].float()
        if float(ref.norm()) < 1e-8:
            valid_idx = gt["valid"].nonzero(as_tuple=True)[0]
            if len(valid_idx) == 0:
                raise ValueError(f"seg {seg} has no GT reference")
            ref = gt["emb_pl"][int(valid_idx[0])].float()
        ref = F.normalize(ref, dim=0)
        out = (boxes, gt["emb_pl"].float(), valid, ref)
        self._cache[seg] = out
        return out

    def face_mask(self, pred_x0, segs):
        """Latent mask using the active GT or Teacher identity crop boxes."""
        mask = torch.zeros_like(pred_x0, dtype=torch.float32)
        for b, seg in enumerate(segs):
            seg = int(seg)
            if seg not in self.available:
                continue
            boxes, _, valid, _ = self._seg(seg)
            for t in range(min(pred_x0.shape[1], boxes.shape[0])):
                if not bool(valid[t]):
                    continue
                x0, y0, x1, y1 = [float(v) for v in boxes[t]]
                lx0 = max(0, math.floor(x0 / 8.0) - 2)
                ly0 = max(0, math.floor(y0 / 8.0) - 2)
                lx1 = min(104, math.ceil(x1 / 8.0) + 2)
                ly1 = min(60, math.ceil(y1 / 8.0) + 2)
                if lx1 > lx0 and ly1 > ly0:
                    mask[b, t, :, ly0:ly1, lx0:lx1] = 1.0
        return mask

    def losses_block(self, pred_block, segs, block_index):
        """Encode only the current 4-latent block and reuse the early anchor.

        This is gradient-equivalent to evaluating the full prefix with detached
        history, but avoids re-encoding every historical frame on every block.
        """
        if not hasattr(self, "_early_block_embeddings"):
            self._early_block_embeddings = {}
        total, log = None, {"identity_absolute": [], "identity_relative": [],
                            "identity_total": []}
        used = 0
        start = 4 * int(block_index)
        for b, seg in enumerate(segs):
            seg = int(seg)
            if seg not in self.available:
                continue
            boxes, target, valid, ref = self._seg(seg)
            indices = [t for t in range(start, start + 4) if bool(valid[t])]
            if not indices:
                continue
            z = pred_block[b]
            crops = torch.stack([latent_crop(z[t - start], boxes[t]) for t in indices])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, q = checkpoint(self.model, crops, use_reentrant=False)
            q = q.float()
            a = F.normalize(target[indices].to(self.device).float(), dim=-1)
            ref = ref.to(self.device)
            student_curve = (q * ref).sum(-1)
            gt_curve = (a * ref).sum(-1)

            if block_index == 0:
                self._early_block_embeddings[seg] = []
            self._early_block_embeddings[seg].append(student_curve.detach())
            early_student = torch.cat(self._early_block_embeddings[seg])[:10]
            s_early = early_student.mean().detach()
            gt_early_ids = [t for t in range(min(10, 4 * (block_index + 1)))
                            if bool(valid[t])]
            a_early = F.normalize(target[gt_early_ids].to(self.device).float(), dim=-1)
            g_early = (a_early * ref).sum(-1).mean()

            absolute = F.relu(
                gt_curve - self.absolute_delta - student_curve).mean()
            relative = F.relu(
                (s_early - student_curve) - (g_early - gt_curve)).mean()
            value = (self.absolute_weight * absolute
                     + self.relative_weight * relative)
            total = value if total is None else total + value
            used += 1
            log["identity_absolute"].append(float(absolute.detach()))
            log["identity_relative"].append(float(relative.detach()))
            log["identity_total"].append(float(value.detach()))
        if total is None:
            return None, log
        total = total / used
        for k in log:
            log[k] = sum(log[k]) / len(log[k])
        return total, log

    def losses(self, pred_x0, segs, full_traj_weight=0.0, tail_start=10,
               full_absolute_weight=0.0, allow_late_anchor=False):
        total, log = None, {"identity_absolute": [], "identity_relative": [],
                            "identity_full_traj": [], "identity_full_absolute": [],
                            "identity_total": []}
        used = 0
        for b, seg in enumerate(segs):
            seg = int(seg)
            if seg not in self.available:
                continue
            boxes, target, valid, ref = self._seg(seg)
            z = pred_x0[b]
            indices = [t for t in valid.nonzero(as_tuple=False).flatten().tolist()
                       if t < z.shape[0]]
            early = [i for i, t in enumerate(indices) if t < 10]
            if not early and allow_late_anchor:
                # Evaluation-only fallback for GT whose early frames have no
                # detected face: anchor on the earliest valid latent frames.
                early = list(range(min(4, len(indices))))
            if not early:
                continue
            crops = torch.stack([latent_crop(z[t], boxes[t]) for t in indices])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, q = checkpoint(self.model, crops, use_reentrant=False)
            q = F.normalize(q.float(), dim=-1)
            a = F.normalize(target[indices].to(self.device).float(), dim=-1)
            ref = ref.to(self.device)
            student_curve = (q * ref).sum(-1)
            gt_curve = (a * ref).sum(-1)
            s_early = student_curve[early].mean().detach()
            g_early = gt_curve[early].mean()

            # Directly fit the GT identity curve without a hinge or margin.
            absolute = F.smooth_l1_loss(student_curve, gt_curve, beta=0.1)
            relative = F.relu(
                (s_early - student_curve) - (g_early - gt_curve)).mean()
            full_absolute = (1.0 - (q * a).sum(-1)).mean()
            full_traj = torch.zeros((), device=q.device)
            if full_traj_weight > 0 and q.shape[0] > 4:
                # Full-vector trajectory residuals: a 1-second anchor covers
                # middle and tail frames, while all adjacent pairs constrain
                # local motion. GT's natural pose/expression changes remain valid.
                s_anchor = F.normalize(q[:4].mean(dim=0), dim=0).detach()
                g_anchor = F.normalize(a[:4].mean(dim=0), dim=0)
                student_delta = q[4:] - s_anchor
                gt_delta = a[4:] - g_anchor
                anchor_loss = F.smooth_l1_loss(student_delta, gt_delta, beta=0.1)
                student_steps = q[1:] - q[:-1]
                gt_steps = a[1:] - a[:-1]
                step_loss = F.smooth_l1_loss(student_steps, gt_steps, beta=0.1)
                full_traj = anchor_loss + step_loss
            value = (self.absolute_weight * absolute
                     + self.relative_weight * relative
                     + full_traj_weight * full_traj
                     + full_absolute_weight * full_absolute)
            total = value if total is None else total + value
            used += 1
            log["identity_absolute"].append(float(absolute.detach()))
            log["identity_relative"].append(float(relative.detach()))
            log["identity_full_traj"].append(float(full_traj.detach()))
            log["identity_full_absolute"].append(float(full_absolute.detach()))
            log["identity_total"].append(float(value.detach()))
        if total is None:
            return None, log
        total = total / used
        for k in log:
            log[k] = sum(log[k]) / len(log[k])
        return total, log
