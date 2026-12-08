"""Stage 1: factor-supervised ODE warmup on cached teacher trajectories.

Phase A adaptor only, phase B adds LoRA, phase C adds the full causal backbone
(the shared audio encoder stays frozen). The loss is the teacher regression on
pred_x0 plus the latent-factor-proxy terms.
"""
import argparse
import os
import sys
import time

# The lip proxy backbone is per-frame; set before the arm imports the identity
# block, whose module-level TUBE_T otherwise defaults to 2.
os.environ.setdefault("LM_TUBE_T", "1")

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import paths
from utils import logging as _log


def _init_logger(experiment_name, config):
    """Rank-0 experiment tracking; a no-op when logging is disabled."""
    return _log.init(experiment_name, config)
from utils.pairs_dataset import PairsDataset, PAIRS as PAIRS_DIR
from model.student import build_student, set_phase
from trainer.dmd import seg_mouth_box as tda_mouth_box

PROMPT = ("A medium close-up shot from a static camera captures a person "
          "speaking to the camera, natural expression and head movement, "
          "clear facial features, soft even lighting, talking head video.")
OUT = os.path.join(paths.OUTPUT_DIR, "warmup")


def main():
    global swan
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["A", "B", "C"], default="A")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--log-iters", type=int, default=20)
    ap.add_argument("--preview-iters", type=int, default=100)
    ap.add_argument("--ckpt-iters", type=int, default=500)
    ap.add_argument("--latents-dir", default="latents")
    ap.add_argument("--full-data", action="store_true",
                    help="use original2081 + AVS3693 + Panda3607 filtered datasets")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--exp-name", default="",
                    help="SwanLab experiment name (default: warmup_phaseX)")
    ap.add_argument("--resume", default="")
    ap.add_argument("--mouth-w", type=float, default=0.0,
                    help="mouth-region MSE weight multiplier (0=off). "
                         "latent-space mask: pixel box /8")
    ap.add_argument("--face-w", type=float, default=0.0,
                    help="face-region (identity) MSE weight multiplier "
                         "(0=off), same mask machinery, SCRFD face bbox")
    ap.add_argument("--audio-dropout", type=float, default=0.0,
                    help="prob of zeroing a sample's audio_emb (CFG-style "
                         "condition dropout: forces the audio pathway to "
                         "matter when audio IS present)")
    ap.add_argument("--latent-identity", default=paths.IDENTITY_PROXY_CKPT,
                    help="per-latent residual ArcFace encoder checkpoint "
                         "(default: <weights>/lfp_identity.pt)")
    ap.add_argument("--identity-w", type=float, default=0.0,
                    help="weight of the latent identity loss (0=off)")
    ap.add_argument("--identity-absolute", type=float, default=1.0,
                    help="weight for the absolute GT identity-level anchor")
    ap.add_argument("--identity-relative", type=float, default=1.0,
                    help="weight for early/late drift exceeding the GT change")
    ap.add_argument("--identity-delta", type=float, default=0.05,
                    help="tolerance below the GT absolute identity similarity")
    ap.add_argument("--teacher-identity-dir",
                    default=paths.TEACHER_IDENTITY,
                    help="teacher per-latent face tracks for the student crop")
    ap.add_argument("--latent-syncnet", default=paths.LIP_PROXY_CKPT,
                    help="frozen latent visual SyncNet checkpoint "
                         "(default: <weights>/lfp_lip_sync.pt)")
    ap.add_argument("--sync-w", type=float, default=0.0,
                    help="weight of the latent SyncNet loss (0=off)")
    ap.add_argument("--sync-mode", choices=["embedding", "contrastive"],
                    default="embedding")
    ap.add_argument("--sync-contrast-margin", type=float, default=0.5)
    ap.add_argument("--sync-contrast-w", type=float, default=1.0)
    args = ap.parse_args()
    lr = args.lr or (1e-5 if args.phase == "A" else 1.5e-6)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device(f"cuda:{local}")
    torch.manual_seed(42 + rank)

    pipe = build_student(device)
    set_phase(pipe, args.phase)
    if args.resume:
        sd = torch.load(args.resume, map_location="cpu")
        pipe.generator.model.audio_adaptor.load_state_dict(sd["adaptor"])
        if "backbone" in sd:
            pipe.generator.model.load_state_dict(sd["backbone"], strict=False)
        elif "lora" in sd:
            pipe.generator.model.load_state_dict(sd["lora"], strict=False)
        print(f"[r{rank}] resumed from {args.resume}")
    model = pipe.generator.model
    model.gradient_checkpointing = True
    model.train()
    ddp = DDP(pipe.generator, device_ids=[local], find_unused_parameters=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.0, 0.999), weight_decay=0.01)

    # fixed prompt embedding (T5 once, then free)
    from utils.wan_wrapper import WanTextEncoder
    with torch.no_grad():
        tenc = WanTextEncoder()
        tenc.text_encoder.to(device=device, dtype=torch.bfloat16)
        out = tenc([PROMPT])["prompt_embeds"]
        pemb = out[0] if isinstance(out, list) else out
        pemb = pemb.to(device=device, dtype=torch.bfloat16)
        if pemb.dim() == 2:
            pemb = pemb.unsqueeze(0)
    del tenc
    torch.cuda.empty_cache()

    if args.full_data:
        from torch.utils.data import ConcatDataset
        ds_original = PairsDataset(
            device, latents_dir="latents_clean_v3_gradual",
            root=paths.PAIRS)
        ds_avs = PairsDataset(
            device, latents_dir="latents_20",
            root=os.path.join(paths.DATA_DIR, "pairs_avspeech"),
            allowlist=os.path.join(paths.DATA_DIR, "avspeech_clean_allowlist.json"))
        ds_panda = PairsDataset(
            device, latents_dir="latents_20",
            root=os.path.join(paths.DATA_DIR, "pairs_panda"),
            allowlist=os.path.join(paths.DATA_DIR, "panda_clean_allowlist.json"))
        ds = ConcatDataset([ds_original, ds_avs, ds_panda])
        print(f"[data] original={len(ds_original)} avs={len(ds_avs)} "
              f"panda={len(ds_panda)} total={len(ds)}", flush=True)
    else:
        ds = PairsDataset(device, latents_dir=args.latents_dir)

    identity_arm = None
    if args.latent_identity:
        from model.identity_arm import LatentIdentityArm
        identity_arm = LatentIdentityArm(
            device, args.latent_identity,
            teacher_track_dir=args.teacher_identity_dir,
            absolute_weight=args.identity_absolute,
            relative_weight=args.identity_relative,
            absolute_delta=args.identity_delta)

    sync_arm = None
    if args.latent_syncnet:
        from model.sync_arm import LatentSyncNetArm
        sync_arm = LatentSyncNetArm(
            device, args.latent_syncnet, mode=args.sync_mode,
            contrast_margin=args.sync_contrast_margin,
            contrast_weight=args.sync_contrast_w)

    # ---- region-weighted MSE masks (mouth = lips, face = identity) ----
    # Boxes detected once per segment on ref.jpg (SCRFD), cached to a jsonl
    # under ref_cache. Latent-space mask = pixel box / 8 (832x480 -> 104x60).
    # W = 1 everywhere; face region = face_w; mouth region = mouth_w (mouth
    # overrides face inside the overlap). Loss keeps global MSE scale via
    # sum(se*W)/sum(W)/F/C.
    _masks = {}
    _FACE_BOX_CACHE = os.path.join(paths.REF_CACHE, "_face_boxes.jsonl")

    def _face_box(seg_dir):
        import json as _json
        cached = {}
        if os.path.exists(_FACE_BOX_CACHE):
            for l in open(_FACE_BOX_CACHE):
                try:
                    r = _json.loads(l)
                    cached[r["seg_dir"]] = r["box"]
                except Exception:
                    pass
        if seg_dir in cached:
            return cached[seg_dir]
        box = None
        try:
            import numpy as np
            from evaluation import metrics as eval_af
            from PIL import Image
            from torchvision import transforms
            img = Image.open(os.path.join(seg_dir, "ref.jpg")).convert("RGB")
            img = transforms.Compose([
                transforms.Resize(480),
                transforms.CenterCrop((480, 832))])(img)
            arr = np.array(img)[:, :, ::-1].copy()
            faces = eval_af.get_face_app().get(arr)
            if faces:
                f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                        * (f.bbox[3] - f.bbox[1]))
                box = [float(v) for v in f.bbox]
        except Exception as e:
            print(f"[warmup] face detect failed for {seg_dir}: {e}",
                  flush=True)
        os.makedirs(os.path.dirname(_FACE_BOX_CACHE), exist_ok=True)
        with open(_FACE_BOX_CACHE, "a") as f:
            f.write(_json.dumps({"seg_dir": seg_dir, "box": box}) + "\n")
        return box

    def region_masks(seg_id):
        """-> (W, mouth_bool, face_bool): weight tensor + region masks,
        [60,104] on device, cached per segment. Masks are built whenever
        logging needs them (independent of whether the weight is on)."""
        if seg_id in _masks:
            return _masks[seg_id]
        W = torch.ones(60, 104, device=device)
        mb = torch.zeros(60, 104, dtype=torch.bool, device=device)
        fb = torch.zeros(60, 104, dtype=torch.bool, device=device)
        seg_dir = os.path.join(PAIRS_DIR, "media", f"seg_{seg_id:05d}")
        b = _face_box(seg_dir)
        if b is not None:
            x0, y0, x1, y1 = b
            sl = (slice(int(y0 // 8), int(-(-y1 // 8))),
                  slice(int(x0 // 8), int(-(-x1 // 8))))
            fb[sl] = True
            if args.face_w > 0:
                W[sl] = args.face_w
        b = tda_mouth_box(seg_dir)
        if b is not None:
            x0, x1, y0, y1 = b
            sl = (slice(int(y0 // 8), int(-(-y1 // 8))),
                  slice(int(x0 // 8), int(-(-x1 // 8))))
            mb[sl] = True
            if args.mouth_w > 0:
                W[sl] = args.mouth_w
        _masks[seg_id] = (W, mb, fb)
        return _masks[seg_id]

    fixed_batch = ds[0] if rank == 0 else None      # pinned preview sample
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True)
    dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=0,
                    drop_last=True)

    def cycle(loader, samp):
        while True:
            samp.set_epoch(samp.epoch if hasattr(samp, "epoch") else 0)
            for b in loader:
                yield b
            samp.epoch += 1

    OUT = args.out
    swan = _init_logger(args.exp_name or f"warmup_phase{args.phase}",
                        vars(args) | {"lr": lr, "world": world})
    os.makedirs(OUT, exist_ok=True)

    if rank == 0:
        with torch.no_grad():
            fb = fixed_batch
            fcond = {"prompt_embeds": pemb.expand(1, -1, -1),
                     "audio_emb": fb["audio_emb"], "y": fb["y"]}
            _, fpred = pipe.generator(fb["noisy"], fcond, fb["t"])
        _eval_pixel_metrics(pipe, fb, fpred, 0)
        del fpred, fcond

    step, ostep, t0 = 0, 0, time.time()
    loss_acc = loss_glob = loss_mouth = loss_face = drop_acc = 0.0
    loss_marlin = loss_fmmd = loss_tgtmse = loss_drms = 0.0
    vae_marlin_acc = loss_dynamic_acc = 0.0
    identity_absolute_acc = identity_relative_acc = identity_total_acc = 0.0
    sync_total_acc = sync_conf_acc = sync_dist_acc = 0.0
    sync_target_conf_acc = sync_target_dist_acc = sync_offset_error_acc = 0.0
    it = cycle(dl, sampler)
    while ostep < args.steps:
        for batch in it:
            if ostep >= args.steps:
                break
            B = batch["noisy"].shape[0]
            audio_emb = batch["audio_emb"].squeeze(1)
            if args.audio_dropout > 0:
                # CFG-style condition dropout: zero the whole audio track of
                # a sample w.p. p, so the audio pathway must matter when on
                drop = torch.rand(B, device=device) < args.audio_dropout
                audio_emb = audio_emb.clone()
                audio_emb[drop] = 0.0
                acc_drop = float(drop.float().mean())
            else:
                acc_drop = 0.0
            cond = {"prompt_embeds": pemb.expand(B, -1, -1),
                    "audio_emb": audio_emb,
                    "y": batch["y"].squeeze(1)}
            noisy = batch["noisy"].squeeze(1)
            t = batch["t"].squeeze(1)
            x0 = batch["x0"].squeeze(1)
            _, pred_x0 = ddp(noisy, cond, t)
            segs = [int(s) for s in batch["seg_id"].view(-1)]
            se = (pred_x0[:, 1:].float() - x0.float()).pow(2)
            Wm = [region_masks(s) for s in segs]
            W = torch.stack([w for w, _, _ in Wm], 0).unsqueeze(1).unsqueeze(1)
            loss = (se * W).sum() / (W.sum() * se.shape[1]
                                     * se.shape[2]) / args.accum
            # pixel-space arms, shared decode, every arm_every steps.
            # SKIP on audio-dropped steps: without audio the mouth can't be
            # driven, so the GT lip target would teach unconditional mouth
            # motion — the opposite of what the dropout is for.
            l_marlin_v = l_fmmd_v = l_tgtmse_v = l_drms_v = 0.0
            l_vae_marlin_v = l_dynamic_v = 0.0
            if identity_arm is not None:
                # Exclude the shared reference latent: all 20 identity targets
                # correspond to the continuation frames, not the reference image.
                id_l, id_log = identity_arm.losses(pred_x0[:, 1:], segs)
                if id_l is not None:
                    loss = loss + args.identity_w * id_l / args.accum
                    identity_absolute_acc += id_log["identity_absolute"]
                    identity_relative_acc += id_log["identity_relative"]
                    identity_total_acc += id_log["identity_total"]
            if sync_arm is not None:
                sync_keep = (~drop if args.audio_dropout > 0 else
                             torch.ones(B, dtype=torch.bool, device=device))
                if sync_keep.any():
                    sync_l, sync_log = sync_arm.losses(
                        pred_x0[sync_keep, 1:],
                        [s for s, k in zip(segs, sync_keep) if k])
                    if sync_l is not None:
                        loss = loss + args.sync_w * sync_l / args.accum
                        sync_total_acc += sync_log["sync_total"]
                        sync_conf_acc += sync_log["sync_conf"]
                        sync_dist_acc += sync_log["sync_dist"]
                        sync_target_conf_acc += sync_log["sync_target_conf"]
                        sync_target_dist_acc += sync_log["sync_target_dist"]
                        sync_offset_error_acc += sync_log["sync_offset_error"]
            loss_marlin += l_marlin_v
            loss_tgtmse += l_tgtmse_v
            loss_drms += l_drms_v
            loss_fmmd += l_fmmd_v
            vae_marlin_acc += l_vae_marlin_v
            loss_dynamic_acc += l_dynamic_v
            # per-region readout (logging only, detached)
            with torch.no_grad():
                mb = torch.stack([m for _, m, _ in Wm], 0) \
                    .unsqueeze(1).unsqueeze(1)
                fb = torch.stack([f for _, _, f in Wm], 0) \
                    .unsqueeze(1).unsqueeze(1)
                l_glob = se.mean()
                l_mouth = (se * mb).sum() / mb.sum().clamp_min(1) \
                    / (se.shape[1] * se.shape[2]) if mb.any() else l_glob
                l_face = (se * fb).sum() / fb.sum().clamp_min(1) \
                    / (se.shape[1] * se.shape[2]) if fb.any() else l_glob
            loss.backward()
            loss_acc += loss.item()
            loss_glob += float(l_glob)
            loss_mouth += float(l_mouth)
            loss_face += float(l_face)
            drop_acc += acc_drop
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ostep += 1
            step += 1
            if ostep % args.log_iters == 0:
                # 6-card means: ALL ranks must join the collective (it's
                # outside the rank-0 guard for exactly that reason)
                n = args.log_iters
                _vals = torch.tensor(
                    [loss_acc / n, loss_glob / n, loss_mouth / n,
                     loss_face / n, loss_marlin / n, loss_fmmd / n,
                     drop_acc / n, loss_tgtmse / n, loss_drms / n,
                     vae_marlin_acc / n, loss_dynamic_acc / n,
                     identity_absolute_acc / n, identity_relative_acc / n,
                     identity_total_acc / n, sync_total_acc / n,
                     sync_conf_acc / n, sync_dist_acc / n,
                     sync_target_conf_acc / n, sync_target_dist_acc / n,
                     sync_offset_error_acc / n],
                    device=device)
                if world > 1:
                    dist.all_reduce(_vals, op=dist.ReduceOp.SUM)
                    _vals /= world
                if rank == 0:
                    el = time.time() - t0
                    (v_loss, v_glob, v_mouth, v_face, v_marlin, v_fmmd,
                     v_drop, v_tgtmse, v_drms, v_vae_marlin, v_dynamic,
                     v_id_absolute, v_id_relative, v_id_total,
                     v_sync, v_sync_conf, v_sync_dist, v_sync_tconf, v_sync_tdist,
                     v_sync_off_err) = [float(v) for v in _vals]
                    msg = dict(loss=v_loss,
                               loss_global=v_glob,
                               loss_mouth=v_mouth,
                               loss_face=v_face,
                               loss_marlin=v_marlin,
                               loss_fmmd=v_fmmd,
                               lip_tgt_mse=v_tgtmse,
                               lip_delta_rms=v_drms,
                               vae_marlin=v_vae_marlin,
                               lip_dynamic=v_dynamic,
                               identity_absolute=v_id_absolute,
                               identity_relative=v_id_relative,
                               identity_total=v_id_total,
                               sync_total=v_sync,
                               sync_conf=v_sync_conf,
                               sync_dist=v_sync_dist,
                               sync_target_conf=v_sync_tconf,
                               sync_target_dist=v_sync_tdist,
                               sync_offset_error=v_sync_off_err,
                               audio_dropped=v_drop,
                               sps=ostep / el)
                    swan.log(msg, step=step)
                    print(f"[warmup {args.phase}] ostep {ostep}/{args.steps} "
                          f"loss {msg['loss']:.4f} glob {msg['loss_global']:.4f} "
                          f"mouth {msg['loss_mouth']:.4f} face {msg['loss_face']:.4f} "
                          f"marlin {msg['loss_marlin']:.4f} "
                          f"dyn {msg['lip_dynamic']:.4f} "
                          f"vae {msg['vae_marlin']:.4f} "
                          f"fmmd {msg['loss_fmmd']:.4f} "
                          f"identity_absolute {v_id_absolute:.4f} "
                          f"identity_relative {v_id_relative:.4f} "
                          f"sync {v_sync:.4f} sc {v_sync_conf:.3f}/{v_sync_tconf:.3f} "
                          f"sd {v_sync_dist:.3f}/{v_sync_tdist:.3f} "
                          f"so {v_sync_off_err:.3f} "
                          f"tgtmse {v_tgtmse:.5f} drms {v_drms:.5f} "
                          f"drop {msg['audio_dropped']:.2f} "
                          f"{msg['sps']:.2f} step/s "
                          f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}G",
                          flush=True)
                loss_acc = loss_glob = loss_mouth = loss_face = drop_acc = 0.0
                loss_marlin = loss_fmmd = loss_tgtmse = loss_drms = 0.0
                vae_marlin_acc = loss_dynamic_acc = 0.0
                identity_absolute_acc = identity_relative_acc = identity_total_acc = 0.0
                sync_total_acc = sync_conf_acc = sync_dist_acc = 0.0
                sync_target_conf_acc = sync_target_dist_acc = sync_offset_error_acc = 0.0
            if rank == 0 and ostep % args.preview_iters == 0:
                with torch.no_grad():
                    fb = fixed_batch
                    fcond = {"prompt_embeds": pemb.expand(1, -1, -1),
                             "audio_emb": fb["audio_emb"], "y": fb["y"]}
                    _, fpred = pipe.generator(fb["noisy"], fcond, fb["t"])
                _preview(pipe, fb, fpred, fb["x0"], ostep)
                _eval_pixel_metrics(pipe, fb, fpred, ostep)
            if rank == 0 and ostep % args.ckpt_iters == 0:
                _save(pipe, ostep, args.phase)
    if rank == 0:
        _save(pipe, ostep, args.phase, final=True)
    dist.destroy_process_group()


_PREVIEW_VAE = None


@torch.no_grad()
def _preview(pipe, batch, pred_x0, x0, step):
    try:
        from torchvision.io import write_video
        global _PREVIEW_VAE
        if _PREVIEW_VAE is None:
            # Previews use the official Wan VAE only.
            _PREVIEW_VAE = pipe.vae
        pred = pred_x0[:1]                                 # [1,21,...] includes frame0
        tgt = torch.cat([batch["noisy"].squeeze(1)[:1, 0:1].float(),
                         x0[:1].float()], dim=1)             # [1,21,...] real ref + real content
        # Official Wan VAE: frame-first [1,21,16,60,104] -> [1,81,3,480,832] in [-1,1].
        pv = _PREVIEW_VAE.decode_to_pixel(pred.float())[0]
        tv = _PREVIEW_VAE.decode_to_pixel(tgt.float())[0]
        comb = torch.cat([pv, tv], dim=2)                    # top pred, bottom gt
        comb = ((comb.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).cpu()
        os.makedirs(f"{OUT}/preview", exist_ok=True)
        path = f"{OUT}/preview/step_{step:06d}.mp4"
        write_video(path, comb.permute(0, 2, 3, 1), fps=16)
        if swan is not None:
            try:
                import imageio.v2 as imageio
                frames = comb.permute(0, 2, 3, 1)[::2]          # 40 frames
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


@torch.no_grad()
def _eval_pixel_metrics(pipe, batch, pred_x0, step):
    """Independent pixel SyncNet/ArcFace on the pinned validation sample."""
    try:
        import json
        import numpy as np
        from evaluation import metrics as eval_af
        from torchvision.io import write_video

        seg = int(batch["seg_id"])
        if seg >= 20000:
            root = os.path.join(paths.DATA_DIR, "pairs_panda")
        elif seg >= 10000:
            root = os.path.join(paths.DATA_DIR, "pairs_avspeech")
        else:
            root = PAIRS_DIR
        media = os.path.join(root, "media", f"seg_{seg:05d}")
        os.makedirs(f"{OUT}/eval", exist_ok=True)
        video = f"{OUT}/eval/step_{step:06d}.mp4"
        vae_dtype = next(pipe.vae.model.parameters()).dtype
        pixels = pipe.vae.decode_to_pixel(
            pred_x0.to(dtype=vae_dtype), use_cache=False)[0]
        if pixels.shape[0] != 81:
            raise RuntimeError(f"expected 81 decoded frames, got {pixels.shape[0]}")
        frames = ((pixels.clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).cpu()
        write_video(video, frames.permute(0, 2, 3, 1), fps=16)
        del pixels, frames

        track = eval_af.FaceTrack(video)
        ref = eval_af.load_ref_bgr(os.path.join(media, "ref.jpg"))
        audio = eval_af.load_audio_16k(os.path.join(media, "audio.wav"))
        notes = []
        conf, dist, offset = eval_af.metric_sync(track, audio, 15, "cuda:0", notes)
        csim = eval_af.metric_csim(track, ref, notes)
        app = eval_af.get_face_app()
        ref_faces = app.get(ref)
        ref_emb = max(ref_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) *
                      (f.bbox[3] - f.bbox[1])).normed_embedding
        infos = track.analyze()
        sims = [None if info["emb"] is None else float(np.dot(ref_emb, info["emb"]))
                for info in infos]
        first = [v for v in sims[:10] if v is not None]
        last = [v for v in sims[-10:] if v is not None]
        first10 = float(np.mean(first)) if first else None
        last10 = float(np.mean(last)) if last else None
        report = {"step": int(step), "seg": seg, "sync_conf": conf,
                  "sync_dist": dist, "av_offset": offset, "csim": csim,
                  "identity_first10": first10, "identity_last10": last10,
                  "identity_last_minus_first": last10 - first10
                  if first10 is not None and last10 is not None else None}
        with open(f"{OUT}/eval/metrics.jsonl", "a") as f:
            f.write(json.dumps(report) + "\n")
        if swan is not None:
            swan.log({"eval/sync_conf": conf, "eval/sync_dist": dist,
                      "eval/av_offset": offset, "eval/csim": csim,
                      "eval/identity_first10": first10,
                      "eval/identity_last10": last10,
                      "eval/identity_last_minus_first": report["identity_last_minus_first"]},
                     step=step)
        print(f"[eval] step {step} conf {conf:.4f} dist {dist:.4f} "
              f"offset {offset} csim {csim:.4f} "
              f"drift {report['identity_last_minus_first']:+.4f}", flush=True)
    except Exception as exc:
        print(f"pixel eval failed at step {step}: {type(exc).__name__}: {exc}", flush=True)


def _save(pipe, step, phase, final=False):
    model = pipe.generator.module if hasattr(pipe.generator, "module") else pipe.generator
    m = model.model
    pack = {"adaptor": m.audio_adaptor.state_dict(), "phase": phase, "step": step}
    if phase == "B":
        pack["lora"] = {k: v for k, v in m.state_dict().items() if "lora_" in k}
    elif phase == "C":
        pack["backbone"] = {k: v for k, v in m.state_dict().items()
                            if "audio_encoder" not in k}
    name = f"warmup_phase{phase}_step{step:06d}{'_final' if final else ''}.pt"
    torch.save(pack, os.path.join(OUT, name))
    print(f"saved {name}", flush=True)


if __name__ == "__main__":
    main()
