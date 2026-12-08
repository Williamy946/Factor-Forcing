"""Condition-only dataset for DMD (collected + AVSpeech condition dirs).

Each item: ref.jpg + audio.wav from a segment dir -> ref latent, audio_emb, y,
and a `noisy` placeholder whose frame 0 is the ref latent (the trainer only
uses batch["noisy"][:, :1] as initial_latent; the rest is unused).
No .pt teacher pairs required (DMD rolls from its own noise).
"""
import csv
import os
import paths

import numpy as np
import torch
import torch.utils.data as tud
from PIL import Image
from torchvision import transforms

WAV2VEC = paths.WAV2VEC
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
        # global AV-offset correction, same as
        # pairs_dataset._AudioEncoder: AF_AUDIO_SHIFT_MS rolls the waveform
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


class CondDataset(tud.Dataset):
    def __init__(self, device, manifest_csv):
        self.dirs = [r["seg_dir"] for r in csv.DictReader(open(manifest_csv))]
        self.device = device
        self._audio = None
        self._vae = None
        self.resize = transforms.Resize(480)
        self.crop = transforms.CenterCrop((480, 832))
        self.totensor = transforms.ToTensor()

    def __len__(self):
        return len(self.dirs)

    def _lazy(self):
        if self._audio is None:
            self._audio = _AudioEncoder()
        if self._vae is None:
            from utils.wan_wrapper import WanVAEWrapper
            self._vae = WanVAEWrapper()
            self._vae.model.to(self.device)

    def _ref_latent(self, seg_dir):
        img = Image.open(os.path.join(seg_dir, "ref.jpg")).convert("RGB")
        pv = self.totensor(self.crop(self.resize(img)))
        pv = (pv.unsqueeze(1).unsqueeze(0) * 2 - 1.0)
        lat = self._vae.encode_to_latent(pv.to(self.device))
        return lat[0, 0]

    def __getitem__(self, idx):
        self._lazy()
        seg_dir = self.dirs[idx]
        dev = self.device
        ref = self._ref_latent(seg_dir).to(torch.bfloat16)          # [16,60,104]
        audio_emb = self._audio(os.path.join(seg_dir, "audio.wav"),
                                N_FRAMES).to(dev, torch.bfloat16)   # [81,10752]
        noisy = torch.zeros(F_LAT, 16, 60, 104, device=dev, dtype=torch.bfloat16)
        noisy[0] = ref
        y_img = ref.unsqueeze(1).repeat(1, F_LAT, 1, 1)
        msk = torch.ones(1, F_LAT, 60, 104, device=dev)
        msk[:, 0] = 0.0
        y = torch.cat([y_img, msk], dim=0).to(torch.bfloat16)       # [17,21,60,104]
        return {
            "noisy": noisy.unsqueeze(0),                            # [1,21,16,60,104]
            "audio_emb": audio_emb.unsqueeze(0),                    # [1,81,10752]
            "y": y.unsqueeze(0),                                    # [1,17,21,60,104]
            # full seg_dir path (string): the trainer's teacher-condition and
            # arm-reference loaders read ref.jpg/audio.wav straight from it
            "seg_id": seg_dir,
        }
