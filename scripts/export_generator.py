#!/usr/bin/env python3
"""Export a generator-only inference checkpoint from a training checkpoint.

DMD checkpoints carry the critic, the EMA shadow and bookkeeping alongside the
generator. Inference needs only the audio adaptor and the LoRA deltas, so this
writes a small file containing exactly those:

    python scripts/export_generator.py \
        --ckpt <run>/checkpoints/dmd_step050000_it000002.pt \
        --out ckpts/dmd_final.pt

The output loads with model.student.load_student_checkpoint like any other
student checkpoint (format "dmd", generator-only variant).
"""
import argparse
import os

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ema", action="store_true",
                        help="export the EMA shadow instead of the live weights")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if os.path.exists(args.out) and not args.overwrite:
        raise SystemExit(f"{args.out} exists; pass --overwrite to replace it")

    source = os.path.realpath(args.ckpt) if os.path.islink(args.ckpt) else args.ckpt
    state = torch.load(source, map_location="cpu", weights_only=False, mmap=True)

    generator = state["generator"]
    adaptor = generator["adaptor"]
    lora = generator["lora"]
    if args.ema:
        shadow = state.get("ema")
        if not shadow:
            raise SystemExit("checkpoint has no EMA shadow")
        lora = {key: value for key, value in shadow.items() if "lora_" in key}

    pack = {
        "format": "dmd_generator",
        "generator": {"adaptor": adaptor, "lora": lora},
        "step": state.get("step"),
        "iter": state.get("iter"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    temporary = args.out + ".tmp"
    torch.save(pack, temporary)
    os.replace(temporary, args.out)

    adaptor_params = sum(value.numel() for value in adaptor.values())
    lora_params = sum(value.numel() for value in lora.values())
    print(f"source        : {source}")
    print(f"weights       : {'EMA shadow' if args.ema else 'live generator'}")
    print(f"adaptor       : {adaptor_params/1e6:.1f}M params ({len(adaptor)} tensors)")
    print(f"lora          : {lora_params/1e6:.1f}M params ({len(lora)} tensors)")
    print(f"dropped       : critic, ema, bookkeeping")
    print(f"written       : {args.out} "
          f"({os.path.getsize(args.out)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
