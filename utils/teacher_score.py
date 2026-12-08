"""Frozen Wan2.2-S2V-14B teacher providing the real score for DMD.

Wraps the patched official WanS2V living under the `wan22` package, kept as a
separate namespace from the student's own `wan` package so the two cannot
collide. Conditioning is built exactly as for the training pairs:
    ref_latents    = VAE(ref.jpg)                     [16, 1, 60, 104]
    motion_latents = VAE(zeros [1,3,73,480,832])      [16, 19, 60, 104]
    cond_zero      = zeros                            [16, 20, 60, 104]
    audio_input    = encode_audio(wav, 80)            [1, L, C_a, 80]
    seq_len = 31200, motion_frames = [73, 19], drop_motion_frames = True

DMD real score defaults to CFG scale 1.0 (no-CFG), v = v_c. Set
S2V_SYNC_WINDOW=1 to apply the LipForcing CFG window at ODE indices
20..40 (mapped from the continuous timestep), while other steps stay no-CFG.
The window scale defaults to 4.5 and can be overridden with S2V_CFG_SCALE.
"""
import os
import sys
from collections import OrderedDict

import torch

import paths

# compat shim: accelerate 1.12 + safetensors 0.7 (torch.device -> str)
import safetensors.torch as _st
_orig_safe_open = _st.safe_open


def _safe_open_str(filename, framework="pt", device="cpu", **kw):
    return _orig_safe_open(filename, framework=framework, device=str(device), **kw)


_st.safe_open = _safe_open_str

from wan22.configs import WAN_CONFIGS
from wan22.speech2video import WanS2V

CKPT = os.environ.get("S2V_CKPT", paths.TEACHER_CKPT)
PROMPT = paths.PROMPT
H, W = 480, 832
INFER_FRAMES = 80


class TeacherScore:
    def __init__(self, device, prompt=PROMPT, offload_blocks=False):
        device = torch.device(device)
        self.device = device
        self.offload_blocks = offload_blocks
        cfg = WAN_CONFIGS["s2v-14B"]
        self.cfg = cfg
        self.model = WanS2V(config=cfg, checkpoint_dir=CKPT,
                            device_id=device.index if device.index is not None else 0,
                            t5_fsdp=False, dit_fsdp=False, use_sp=False,
                            t5_cpu=False, convert_model_dtype=False)
        dtype = self.model.param_dtype
        nm = self.model.noise_model
        if offload_blocks:
            # Tight-memory mode: stream only the last S2V_OFFLOAD_BLOCKS DiT
            # blocks (default all 40). A partial count keeps the remaining
            # blocks resident, trading back some GPU memory for less PCIe I/O.
            offload_count = int(os.environ.get(
                "S2V_OFFLOAD_BLOCKS", str(len(nm.blocks))))
            offload_count = max(0, min(len(nm.blocks), offload_count))
            for name, child in nm.named_children():
                if name != "blocks":
                    child.to(device)
            if torch.is_tensor(getattr(nm, "freqs", None)):
                nm.freqs = nm.freqs.to(device)
            def _blk_pre(m, a):
                m.to(device)                    # hook return None: keep args
            def _blk_post(m, a, o):
                m.to("cpu")                     # hook return None: keep output
            for index, blk in enumerate(nm.blocks):
                if index < len(nm.blocks) - offload_count:
                    blk.to(device)
                    continue
                blk.to("cpu")
                blk.register_forward_pre_hook(_blk_pre)
                blk.register_forward_hook(_blk_post)
            print(f"[teacher] offload_blocks={offload_count}/{len(nm.blocks)}",
                  flush=True)
        else:
            nm.to(device)
        nm.eval().requires_grad_(False)

        # fixed prompt contexts (T5 to GPU for the encode, then back to CPU)
        self.model.text_encoder.model.to(device)
        self.context = self.model.text_encoder([prompt], device)
        self.context_null = self.model.text_encoder([cfg.sample_neg_prompt], device)
        # drop the T5 entirely: it is never used again (pred_x0 and
        # prepare_condition only touch noise_model / vae / audio encoder).
        # Keeping it on CPU cost ~19G fp32 PER RANK forever — 6 ranks = 114G
        # permanent host RAM, which (with the 6-way simultaneous 70G load
        # transient) pushed the box into kernel OOM kills under any co-tenant
        # pressure. meta-device swap keeps the object shell valid.
        self.model.text_encoder.model.to(torch.device("meta"))
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        # segment-independent conditionals
        mf = cfg.transformer.motion_frames                            # 73
        motion_pix = torch.zeros([1, 3, mf, H, W], dtype=dtype, device=device)
        self.motion_lat = torch.stack(self.model.vae.encode(motion_pix))[0]
        del motion_pix
        lat_tf = (INFER_FRAMES + 3 + mf) // 4 - (mf + 3) // 4         # 20
        self.lat_tf = lat_tf
        self.cond_zero = torch.zeros(16, lat_tf, H // 8, W // 8,
                                     dtype=dtype, device=device)
        self.seq_len = lat_tf * (H // 8) * (W // 8) // 4              # 31200
        self.motion_frames = [mf, (mf + 3) // 4]                      # [73, 19]
        self._conds = OrderedDict()                                   # seg_id LRU
        self._cache_size = 64
        torch.cuda.empty_cache()

    @torch.no_grad()
    def prepare_condition(self, seg_id, ref_jpg, wav_path):
        """Per-segment teacher conditionals, LRU-cached (~64 entries)."""
        if seg_id in self._conds:
            self._conds.move_to_end(seg_id)
            return self._conds[seg_id]
        from PIL import Image
        from torchvision import transforms
        img = Image.open(ref_jpg).convert("RGB")
        pv = transforms.ToTensor()(transforms.CenterCrop((H, W))(
            transforms.Resize(min(H, W))(img)))
        pv = pv.unsqueeze(1).unsqueeze(0) * 2 - 1.0
        pv = pv.to(dtype=self.model.vae.dtype, device=self.model.vae.device)
        ref = torch.stack(self.model.vae.encode(pv))[0]               # [16,1,60,104]
        audio, _ = self.model.encode_audio(wav_path, infer_frames=INFER_FRAMES)
        cond = {"ref_latents": ref,
                "motion_latents": self.motion_lat,
                "cond_states": self.cond_zero,
                "audio_input": audio[..., :INFER_FRAMES]}
        self._conds[seg_id] = cond
        if len(self._conds) > self._cache_size:
            self._conds.popitem(last=False)
        return cond

    @torch.no_grad()
    def pred_x0(self, x_t, t, conds, lip_mask=None):
        """Teacher x0 prediction at (x_t, t), with optional regional CFG.

        x_t:   [B, F, 16, 60, 104] student layout (frame-first), on device.
        t:     [B] float warped timesteps (same grid as the student scheduler).
        conds: one cond dict from prepare_condition (broadcast) or a list of B.
        Returns [B, F, 16, 60, 104] x0 (frame-first, float32).
        """
        B, F = x_t.shape[:2]
        if isinstance(conds, dict):
            conds = [conds] * B
        assert len(conds) == B
        dtype = self.model.param_dtype
        xs = [u.to(dtype) for u in x_t.permute(0, 2, 1, 3, 4)]        # [16,F,60,104]
        tb = t.to(device=self.device, dtype=torch.float32)
        arg_c = dict(context=self.context * B, seq_len=self.seq_len,
                     cond_states=[c["cond_states"][:, :F] for c in conds],
                     motion_latents=[c["motion_latents"] for c in conds],
                     ref_latents=[c["ref_latents"] for c in conds],
                     audio_input=torch.cat(
                         [c["audio_input"][..., :4 * F] for c in conds], dim=0),
                     motion_frames=self.motion_frames, drop_motion_frames=True)
        # LipForcing Sync-Window: middle ODE band uses configurable CFG
        # (default 4.5); all other steps keep the no-CFG branch.
        ode_index = int(round(float(tb[0].item()) * 0.049))
        use_cfg = (os.environ.get("S2V_SYNC_WINDOW") == "1"
                   and 20 <= ode_index <= 40)
        if use_cfg:
            arg_u = dict(arg_c)
            arg_u["context"] = self.context_null * B
            arg_u["audio_input"] = 0.0 * arg_c["audio_input"]
            with torch.amp.autocast("cuda", dtype=dtype):
                v_c = self.model.noise_model(xs, t=tb, **arg_c)
                v_u = self.model.noise_model(xs, t=tb, **arg_u)
            cfg_scale = float(os.environ.get("S2V_CFG_SCALE", "4.5"))
            if lip_mask is None:
                guidance = cfg_scale
            else:
                # v is channel-first; the arm's lip mask is frame-first.
                guidance = 1.0 + (cfg_scale - 1.0) * lip_mask.permute(0, 2, 1, 3, 4)
            v = torch.stack([
                u + (guidance[i] if lip_mask is not None else guidance) * (c - u)
                for i, (c, u) in enumerate(zip(v_c, v_u))
            ], dim=0)
        else:
            with torch.amp.autocast("cuda", dtype=dtype):
                v_c = self.model.noise_model(xs, t=tb, **arg_c)
            v = torch.stack(v_c, dim=0)
        if v.dim() != 5:
            mask_shape = None if lip_mask is None else tuple(lip_mask.shape)
            raise RuntimeError(
                f"unexpected teacher output {tuple(v.shape)}, lip_mask {mask_shape}")
        v = v.permute(0, 2, 1, 3, 4).float()                          # [B,F,16,60,104]
        sigma = (tb / 1000.0).view(B, 1, 1, 1, 1)
        return x_t.float() - sigma * v
