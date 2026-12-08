#!/usr/bin/env python3
"""Generate one streaming talking-avatar clip from a reference frame + audio.

    python inference.py --ref ref.jpg --audio speech.wav --ckpt <student.pt> \
        --out outputs/demo --steps 1000,750,500,250

The reference frame is encoded once with the Wan2.1 VAE and committed as the
first latent; the remaining 20 latents are generated block-causally, so the
model streams instead of re-encoding the whole clip. The official Wan VAE
decodes 21 latents to exactly 81 pixel frames (1 reference + 80 generated) at
16 fps, matching the evaluation protocol.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import paths
from model.student import build_student, load_student_checkpoint, set_phase
from trainer.dmd_rollout import rollout_grad_windows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", required=True, help="reference frame image")
    parser.add_argument("--audio", required=True, help="16 kHz mono speech wav")
    parser.add_argument("--ckpt", default=None,
                        help="student checkpoint (default: <weights>/dmd_final.pt, "
                             "falling back to <weights>/warmup_phaseB_step005000_final.pt)")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--prompt", default=paths.PROMPT)
    parser.add_argument("--steps", default="1000,750,500,250",
                        help="denoising step schedule (4-step by default)")
    parser.add_argument("--blocks", type=int, default=5,
                        help="autoregressive blocks of 4 latent frames")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    return parser.parse_args()


def default_checkpoint():
    """Final distilled student, else the stage-1 warmup checkpoint."""
    for candidate in (paths.DMD_CKPT, paths.WARMUP_CKPT):
        if os.path.exists(candidate):
            return candidate
    raise SystemExit(
        f"no student checkpoint found; pass --ckpt or place one at "
        f"{paths.DMD_CKPT}")


def load_reference(path, device, vae, height, width):
    """Resize+centre-crop the reference frame, then encode it to one latent."""
    image = Image.open(path).convert("RGB")
    pipeline = transforms.Compose([
        transforms.Resize(height),
        transforms.CenterCrop((height, width)),
        transforms.ToTensor(),
    ])
    pixels = pipeline(image).unsqueeze(1).unsqueeze(0) * 2 - 1.0
    dtype = next(vae.model.parameters()).dtype
    with torch.no_grad():
        latent = vae.encode_to_latent(pixels.to(device=device, dtype=dtype))
    return latent[0, 0]                                   # [16, 60, 104]


def load_audio_embedding(path, device, frames):
    """Wav2Vec2 features for exactly `frames` pixel frames, plus a zero anchor."""
    from utils.pairs_dataset import _AudioEncoder
    encoder = _AudioEncoder()
    embedding = encoder(path, frames).to(device)           # [81, 10752]
    return embedding.unsqueeze(0).to(torch.bfloat16)


def save_video(path, frames, fps):
    from torchvision.io import write_video
    temporary = path + ".tmp.mp4"
    write_video(temporary, frames, fps=fps)
    os.replace(temporary, path)


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    checkpoint = args.ckpt or default_checkpoint()

    pipeline = build_student(device, ckpt=paths.BACKBONE_INIT)
    loaded = load_student_checkpoint(pipeline, checkpoint)
    set_phase(pipeline, "B")
    steps = [int(value) for value in args.steps.split(",")]
    pipeline.denoise_steps = pipeline._normalize_denoising_steps(
        steps, warp=getattr(pipeline.args, "warp_denoising_step", False))
    pipeline.denoising_step_list = pipeline.denoise_steps

    reference = load_reference(args.ref, device, pipeline.vae,
                               args.height, args.width).to(torch.bfloat16)
    audio = load_audio_embedding(args.audio, device, 80)

    from utils.wan_wrapper import WanTextEncoder
    text_encoder = WanTextEncoder().to(device)
    embeds = text_encoder([args.prompt])["prompt_embeds"]
    if isinstance(embeds, list):
        embeds = embeds[0]
    embeds = embeds.to(device=device, dtype=torch.bfloat16)
    if embeds.dim() == 2:
        embeds = embeds.unsqueeze(0)
    del text_encoder
    torch.cuda.empty_cache()

    mask = torch.ones(1, 21, 60, 104, device=device)
    mask[:, 0] = 0.0
    condition = {
        "prompt_embeds": embeds,
        "audio_emb": audio,
        "y": torch.cat([reference.unsqueeze(1).repeat(1, 21, 1, 1), mask], dim=0)
        .unsqueeze(0).to(torch.bfloat16),
    }

    pipeline.kv_cache_clean = None
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(1, 20, 16, 60, 104, generator=generator,
                        device=device, dtype=torch.bfloat16)
    committed = rollout_grad_windows(pipeline, noise, condition, args.blocks,
                                     initial_latent=reference.unsqueeze(0).unsqueeze(0))
    latents = torch.cat([reference.unsqueeze(0).unsqueeze(0)]
                        + [item.detach() for item in committed], dim=1)

    decode_dtype = next(pipeline.vae.model.parameters()).dtype
    pixels = pipeline.vae.decode_to_pixel(latents.to(decode_dtype), use_cache=False)[0]
    expected = 4 * (latents.shape[1] - 1) + 1
    if pixels.shape != (expected, 3, args.height, args.width):
        raise RuntimeError(f"expected {expected} Wan VAE frames, got {tuple(pixels.shape)}")
    rgb = np.rint(((pixels.float().clamp(-1, 1) + 1) / 2)
                  .permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)

    os.makedirs(args.out, exist_ok=True)
    video_path = os.path.join(args.out, "generated.mp4")
    save_video(video_path, torch.from_numpy(rgb), args.fps)
    report = {
        "reference": os.path.abspath(args.ref),
        "audio": os.path.abspath(args.audio),
        "checkpoint": loaded,
        "prompt": args.prompt,
        "denoise_steps": steps,
        "decoded_frames": int(rgb.shape[0]),
        "content_frames": int(rgb.shape[0]) - 1,
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "decoder": "official Wan2.1 VAE",
        "video": os.path.abspath(video_path),
    }
    with open(os.path.join(args.out, "report.json"), "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
