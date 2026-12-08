#!/usr/bin/env python3
"""CelebV-HQ evaluation: shard generation+metrics across GPUs, then aggregate.

    # one GPU
    python evaluate.py --ckpt outputs/dmd/dmd_step001000_final.pt --out outputs/eval

    # four GPUs (run each rank on its own GPU)
    for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$r \
        python evaluate.py --rank $r --world-size 4 \
        --ckpt outputs/dmd/dmd_step001000_final.pt --out outputs/eval & done

Then aggregate the shards (pooled full-frame FID/FVD by default):

    python evaluate.py --aggregate --out outputs/eval --label factor_forcing
"""
import argparse
import os
import subprocess
import sys

import paths


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--root", default=paths.EVAL_ROOT, help="CelebV-HQ pairs dir")
    parser.add_argument("--out", default=os.path.join(paths.OUTPUT_DIR, "eval_celebvhq"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--steps", default="1000,750,500,250")
    parser.add_argument("--limit", type=int, default=0, help="debug: cap clip count")
    parser.add_argument("--aggregate", action="store_true",
                        help="merge report_rank*.json from --out")
    parser.add_argument("--label", default="")
    parser.add_argument("--expected", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.aggregate:
        command = [sys.executable, "-m", "evaluation.aggregate",
                   "--eval-dir", args.out, "--out", args.out,
                   "--expected", str(args.expected)]
        if args.label:
            command += ["--label", args.label]
        raise SystemExit(subprocess.call(command, cwd=paths.ROOT))

    if not args.ckpt:
        for candidate in (paths.DMD_CKPT, paths.WARMUP_CKPT):
            if os.path.exists(candidate):
                args.ckpt = candidate
                break
        else:
            raise SystemExit("--ckpt is required for generation")
    environment = dict(os.environ,
                       EVAL_CKPT=args.ckpt,
                       EVAL_DENOISE_STEPS=args.steps,
                       PYTHONPATH=paths.ROOT)
    if args.limit:
        environment["EVAL_LIMIT"] = str(args.limit)
    command = [sys.executable, "-m", "evaluation.celebvhq",
               "--root", args.root, "--out", args.out, "--ckpt", args.ckpt,
               "--rank", str(args.rank), "--world-size", str(args.world_size)]
    sys.exit(subprocess.call(command, cwd=paths.ROOT, env=environment))


if __name__ == "__main__":
    main()
