#!/usr/bin/env python3
"""Single training entry point for Factor Forcing.

Stage 1 — factor-supervised ODE warmup (predict the teacher ODE trajectory):

    python train.py warmup --phase B --steps 5000 --out outputs/warmup

Stage 2 — distribution matching distillation (DMD) with the latent factor
proxies supplying the lip-sync and identity supervision:

    python train.py dmd --steps 2500 --out outputs/dmd

Both stages share the same 1.3B causal student, audio cross-attention adaptor
and LoRA. See README.md for the data layout each stage expects.
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["warmup", "dmd"])
    known, rest = parser.parse_known_args()

    if known.stage == "warmup":
        from trainer import warmup
        sys.argv = [sys.argv[0]] + rest
        warmup.main()
    else:
        from trainer import dmd
        sys.argv = [sys.argv[0]] + rest
        dmd.main()


if __name__ == "__main__":
    main()
