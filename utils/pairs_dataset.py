"""Pairs dataset for Phase A/B warmup (TF ODE regression at 16fps).

Each item = one teacher-pair segment:
  latents: x_1000/x_952/x_769/x_555/x0  [16,20,60,104] (channel-first bf16 .pt)
  media:   ref.jpg + audio.wav (5.0s @16k, video 80 px frames @16fps)

Window assembly (i2v, F=21 = 1 ref + 20 latents):
  frame0         = ref VAE latent, t=0
  latent 0-3     = x_555[:, 0:4],   t=555.556
  latent 4-7     = x_769[:, 4:8],   t=769.231
  latent 8-11    = x_952[:, 8:12],  t=952.381
  latent 12-15   = x_1000[:, 12:16], t=1000
  latent 16-19   = x_1000[:, 16:20], t=1000
  audio_emb      = 81 tokens (1 per pixel frame + zero anchor row)
  y              = [ref latent x21, mask(0 on frame0 else 1)] -> [17,21,60,104]
Target: x0 (the 20 non-ref frames).
"""
import json
import os
import paths

import numpy as np
import torch
import torch.utils.data as tud
from PIL import Image
from torchvision import transforms

PAIRS = paths.PAIRS
WAV2VEC = paths.WAV2VEC
META_CACHE = paths.META_CACHE
LEVELS = [0.0] + [555.556] * 4 + [769.231] * 4 + [952.381] * 4 + [1000.0] * 8
FPS = 16
N_FRAMES = 80
F_LAT = 21


class _AudioEncoder:
    def __init__(self):
        from transformers import Wav2Vec2FeatureExtractor
        from wan.models.wav2vec import Wav2VecModel
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC)
        self.enc = Wav2VecModel.from_pretrained(WAV2VEC, local_files_only=True)
        self.enc.feature_extractor._freeze_parameters()

    @torch.no_grad()
    def __call__(self, wav_path, seq_len):
        import soundfile as sf
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            import torchaudio
            audio = torchaudio.functional.resample(
                torch.from_numpy(audio).unsqueeze(0), sr, 16000).squeeze(0).numpy()
        # global AV-offset correction (calibrated once on the training set): shift the
        # waveform by AF_AUDIO_SHIFT_MS before wav2vec so the conditioning
        # lands on the right frame (measured data offset ~ -1.4 frames)
        shift_ms = float(os.environ.get("AF_AUDIO_SHIFT_MS", "0"))
        if shift_ms:
            audio = np.roll(audio, int(round(shift_ms * 16)))
        iv = np.squeeze(self.fe(audio, sampling_rate=16000).input_values)
        iv = torch.from_numpy(iv).float().unsqueeze(0)
        iv = iv[:, :seq_len * int(16000 / FPS)]
        hs = self.enc(iv, seq_len=seq_len, output_hidden_states=True)
        emb = hs.last_hidden_state
        for h in hs.hidden_states:
            emb = torch.cat([emb, h], dim=-1)
        emb = emb.squeeze(0)
        return torch.cat([torch.zeros_like(emb[:1]), emb], dim=0)


class PairsDataset(tud.Dataset):
    def __init__(self, device, latents_dir="latents", root=None, allowlist=None):
        self.root = root or PAIRS
        self.dir = os.path.join(self.root, latents_dir)
        allowed = None
        if allowlist:
            with open(allowlist) as f:
                allowed = {int(k) for k, v in json.load(f).items() if v.get("ok")}
        self.files = sorted(f for f in os.listdir(self.dir)
                            if f.endswith(".pt")
                            and (allowed is None or int(f[4:-3]) in allowed))
        self.device = device
        self._audio = None
        self._vae = None
        self.resize = transforms.Resize(480)
        self.crop = transforms.CenterCrop((480, 832))
        self.totensor = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def _lazy(self):
        if self._audio is None:
            self._audio = _AudioEncoder()
        if self._vae is None:
            from utils.wan_wrapper import WanVAEWrapper
            self._vae = WanVAEWrapper()
            self._vae.model.to(self.device)

    def _ref_latent(self, seg_id):
        img = Image.open(os.path.join(
            self.root, "media", f"seg_{seg_id:05d}", "ref.jpg")).convert("RGB")
        pv = self.totensor(self.crop(self.resize(img)))
        pv = (pv.unsqueeze(1).unsqueeze(0) * 2 - 1.0)
        lat = self._vae.encode_to_latent(pv.to(self.device))   # [1,1,16,60,104]
        return lat[0, 0]                                       # [16,60,104]

    def __getitem__(self, idx):
        pack = torch.load(os.path.join(self.dir, self.files[idx]),
                          map_location="cpu", weights_only=False)
        seg_id = int(pack["seg_id"])
        dev = self.device
        # static-tensor cache (precomputed 2026-10-22): audio_emb and
        # ref_latent are deterministic per segment — load instead of
        # recomputing wav2vec + VAE every single step.
        meta_p = os.path.join(META_CACHE, f"seg_{seg_id:05d}.pt")
        meta = (torch.load(meta_p, map_location="cpu", weights_only=False)
                if os.path.exists(meta_p) else None)
        need_audio = not (meta is not None and "audio_emb" in meta)
        need_ref = not (meta is not None and "ref_latent" in meta)
        if need_audio or need_ref:
            self._lazy()
        if need_ref:
            ref = self._ref_latent(seg_id).to(torch.bfloat16)  # [16,60,104]
        else:
            ref = meta["ref_latent"].to(dev, torch.bfloat16)

        def L(name):
            return pack[name].to(dev, torch.bfloat16)          # [16,20,60,104]

        blocks = [L("x_555")[:, 0:4], L("x_769")[:, 4:8], L("x_952")[:, 8:12],
                  L("x_1000")[:, 12:16], L("x_1000")[:, 16:20]]
        noisy = torch.cat([ref.unsqueeze(1)] + blocks, dim=1)  # [16,21,60,104]
        noisy = noisy.permute(1, 0, 2, 3)                      # [21,16,60,104]
        x0 = L("x0").permute(1, 0, 2, 3)                       # [20,16,60,104]
        t = torch.tensor(LEVELS, device=dev).float()
        if need_audio:
            audio_emb = self._audio(os.path.join(
                self.root, "media", f"seg_{seg_id:05d}", "audio.wav"),
                N_FRAMES).to(dev)                              # [81,10752]
        else:
            audio_emb = meta["audio_emb"].to(dev)

        y_img = ref.unsqueeze(1).repeat(1, F_LAT, 1, 1)        # [16,21,60,104]
        msk = torch.ones(1, F_LAT, 60, 104, device=dev)
        msk[:, 0] = 0.0
        y = torch.cat([y_img, msk], dim=0)                     # [17,21,60,104]
        return {
            "noisy": noisy.unsqueeze(0),                       # [1,21,16,60,104]
            "t": t.unsqueeze(0),                               # [1,21]
            "audio_emb": audio_emb.unsqueeze(0).to(torch.bfloat16),               # [1,81,10752]
            "y": y.unsqueeze(0).to(torch.bfloat16),                               # [1,17,21,60,104]
            "x0": x0.unsqueeze(0),                             # [1,20,16,60,104]
            "seg_id": seg_id,
        }
