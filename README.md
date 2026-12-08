# Factor Forcing

[![arXiv](https://img.shields.io/badge/arXiv-2612.10571-b31b1b.svg)](https://arxiv.org/abs/2612.10571)
[![GitHub Stars](https://img.shields.io/github/stars/Williamy946/Factor-Forcing?style=flat-square&logo=github&label=Stars&cacheSeconds=300)](https://github.com/Williamy946/Factor-Forcing/stargazers)

**Paper: [Factor Forcing: Distillation Beyond Teacher Matching for Streaming Talking Avatars](https://arxiv.org/abs/2612.10571)**

Factor Forcing distils a bidirectional audio-conditioned video teacher into a **1.3B causal
student** that streams talking-head video at 16 fps. The student is supervised by a real
generative teacher (Wan2.2-S2V-14B) and by two **Latent Factor Proxies (LFPs)** that
predict lip-sync and facial identity directly from latent codes, so no VAE decode sits on
the training critical path.

![Factor Forcing overview](assets/workflow.png)

## News

- **[2026-12]** Paper is on arXiv: [arXiv:2612.10571](https://arxiv.org/abs/2612.10571). Code and weights released.

## Installation

```bash
git clone https://github.com/Williamy946/Factor-Forcing.git
cd Factor-Forcing
conda create -n factorforcing python=3.10 -y
conda activate factorforcing
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

Tested with PyTorch 2.5.1 + CUDA 12.1 and PyTorch 2.9.1 + CUDA 12.8. Inference and all
reported numbers were measured on a single 80 GB A800; we have not validated a smaller
card, so treat 80 GB as the tested configuration.

Every path the code uses comes from `paths.py`, which reads an environment variable and
falls back to a folder inside the repository, so nothing needs editing. Weights go in
`ckpts/`, data in `data/`, results in `outputs/`. Point `FF_WEIGHTS_DIR`,
`FF_DATA_DIR` or `FF_OUTPUT_DIR` elsewhere if you keep them on another disk.

## Model weights

Our checkpoints are released in one folder:
**[Google Drive — Factor Forcing ckpt](https://drive.google.com/drive/folders/14bauxpR9ia0D-7-Xq9Dvb3HOsQEMFsf_)**
(5 files, ~13 GB).

| File | Size | Path | Description |
|---|---|---|---|
| `student_init.pt` | 6.0 GB | `ckpts/student_init.pt` | Base student: causal 1.3B backbone + audio path + LoRA, fp32 (1.60B). **Required** — every student checkpoint is a delta on top of it |
| `dmd_final.pt` | 1.1 GB | `ckpts/dmd_final.pt` | Final student after DMD (audio adaptor + LoRA deltas) — default for inference |
| `warmup_phaseB_step005000_final.pt` | 1.1 GB | `ckpts/warmup_phaseB_step005000_final.pt` | Stage-1 warmup student (same two weight groups), the DMD initialisation |
| `lfp_lip_sync.pt` | 1.3 GB | `ckpts/lfp_lip_sync.pt` | Lip-sync LFP |
| `lfp_identity.pt` | 3.4 GB | `ckpts/lfp_identity.pt` | Identity LFP |

Everything else comes from the original projects:

| File | Size | Path | Source |
|---|---|---|---|
| `Wan2.1-T2V-1.3B/` (VAE, UMT5-XXL, tokenizer) | ~10 GB | `ckpts/Wan2.1-T2V-1.3B/` | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) |
| `wav2vec2-base-960h/` | ~360 MB | `ckpts/wav2vec2-base-960h/` | [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) |
| `syncnet_v2.model` | 36 MB | `ckpts/eval/syncnet_v2.model` | [joonson/syncnet_python](https://github.com/joonson/syncnet_python) (`data/syncnet_v2.model`) |
| `inception-2015-12-05.pt` | 96 MB | `ckpts/eval/inception-2015-12-05.pt` | [common_metrics_on_video_quality](https://huggingface.co/JunyaoHu/common_metrics_on_video_quality) |
| `i3d_torchscript.pt` | 51 MB | `ckpts/eval/i3d_torchscript.pt` | [common_metrics_on_video_quality](https://huggingface.co/JunyaoHu/common_metrics_on_video_quality) |

Notes:

- Training from scratch additionally needs the frozen teacher Wan2.2-S2V-14B in
  `ckpts/Wan2.2-S2V-14B/`; inference does not.
- `ckpts/student_init.pt` (1.6B: causal backbone + additive audio path + LoRA, fp32) is the
  base every student checkpoint is loaded on top of, so it is required for inference too,
  not only for retraining stage 1. `inference.py` builds the model from it and then loads
  `dmd_final.pt` on top.
- Retraining the Lip LFP from scratch needs its per-frame trunk in
  `ckpts/lfp_backbone.pt`, also not released — the trained `lfp_lip_sync.pt` already
  contains those weights, so this only matters for a from-scratch LFP run.

### Why these weights only run inside this repository

The student is **not** a stock Wan2.1-T2V-1.3B. We graft an audio condition onto the
causal backbone, so the released checkpoints match the model class defined in this repo
and nothing else:

| Component | Params | Where it lives | In stock Wan2.1-1.3B? |
|---|---|---|---|
| Backbone (causal Wan2.1-1.3B, 30 blocks) | ~1.42B | `ckpts/student_init.pt` | partially — no audio path |
| Per-frame audio cross-attention adaptor | 413.0M | in the released checkpoints | **no** |
| LoRA deltas (rank 128, self/cross-attn `q,k,v,o` + `ffn.0,ffn.2`) | 175.0M | in the released checkpoints | **no** |

The adaptor is a cross-attention branch injected after blocks 4, 8, 12, 16, 20, 24 and 28:
each video frame's tokens attend to that frame's 4 pooled wav2vec2 tokens, and the output
projection is zero-initialised so the graft is an exact identity at step 0
(`model/adaptor.py`).

Two consequences:

- `dmd_final.pt` and `warmup_phaseB_step005000_final.pt` hold **only** the `adaptor` and
  `lora` groups — 588.0M parameters, 1.18 GB in bf16. They are deltas, not a standalone
  model, and must be loaded on top of `ckpts/student_init.pt` through
  `model.student.build_student()` / `load_student_checkpoint()`.
- Pointing a vanilla Wan2.1-1.3B loader (the official Wan repo, Diffusers, ComfyUI, …) at
  these files will report all 700 tensors as unexpected keys and leave the model untrained,
  because the module the weights target does not exist. Building the backbone with
  `build_student()` first and loading the checkpoint second is the only supported path.

The "1.3B" in the name refers to the Wan2.1 backbone; the full student, adaptor and LoRA
included, is ~2.0B.

## Inference

```bash
python inference.py \
  --ref assets/example/ref.jpg \
  --audio assets/example/speech.wav \
  --out outputs/demo
```

This resolves `ckpts/dmd_final.pt` automatically and writes `generated.mp4` (81 frames =
1 reference + 80 generated, 16 fps, 832×480) plus `report.json`. Pass `--ckpt` to use a
different student, `--steps 1000,750,500,250` for the denoising schedule, and
`--blocks 5` for the number of autoregressive blocks.

The reference frame is encoded once and committed as the first latent; the remaining 20
latents are generated block-causally, so the model streams instead of re-encoding the
clip at every step. `inference.py` hard-fails if the decoder does not return exactly 81
frames.

## Training

Both stages share one entry point and use DDP:

```bash
# Stage 1: factor-supervised ODE warmup
torchrun --nproc_per_node=8 train.py warmup --phase B --steps 5000 --out outputs/warmup

# Stage 2: distribution matching distillation
torchrun --nproc_per_node=8 train.py dmd --steps 2500 --out outputs/dmd
```

The LFP arms are on by default and read `ckpts/lfp_lip_sync.pt` and
`ckpts/lfp_identity.pt`; set their weights with `--sync-w` and `--identity-w` (`0`
disables an arm).

Training reads one directory per segment:

```
<FF_PAIRS>/
├── latents/seg_00000.pt      # teacher ODE trajectory (stage 1)
└── media/seg_00000/
    ├── ref.jpg
    ├── audio.wav             # 16 kHz mono, 5 s
    └── clip.mp4              # source frames for GT labels
```

`scripts/export_generator.py` strips a training checkpoint down to its generator.

## Evaluation

```bash
for r in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$r python evaluate.py --rank $r --world-size 4 \
    --ckpt ckpts/dmd_final.pt --out outputs/eval_celebvhq &
done
wait
python evaluate.py --aggregate --out outputs/eval_celebvhq --label factor_forcing
```

Pooled full-video FID/FVD come from `evaluation/pooled.py`. FID uses Inception-2015
pool3 and FVD uses Kinetics-400 I3D, both on full frames with pooled aggregation.
Sync-C/Sync-D use SyncNet v2, and CSIM uses ArcFace from InsightFace. All reported
numbers use the official Wan VAE decoder.

## Acknowledgements

This project builds on several excellent open-source efforts:

- [Self-Forcing](https://github.com/guandeh17/Self-Forcing) — the causal self-forcing
  distillation formulation and streaming rollout this codebase follows.
- [Avatar-Forcing](https://github.com/yuanshi-ustc/AvatarForcing) — the audio-conditioned
  talking-head pipeline, audio cross-attention adaptor and streaming inference.
- [Wan2.1 / Wan2.2](https://github.com/Wan-Video/Wan2.1) by the Alibaba Wan Team — VAE,
  UMT5-XXL text encoder and the S2V teacher model.
- [Wav2Vec2](https://github.com/facebookresearch/fairseq) — audio feature encoder.
- [InsightFace](https://github.com/deepinsight/insightface) — ArcFace, used for identity
  supervision and CSIM.
- [SyncNet](https://github.com/joonson/syncnet_python) — the lip-sync model our evaluation
  follows.
- [pytorch-fid](https://github.com/mseitzer/pytorch-fid) and
  [common_metrics_on_video_quality](https://github.com/JunyaoHu/common_metrics_on_video_quality)
  — reference implementations of the Fréchet metrics.

We thank the authors of all of the above for releasing their code and weights.

## Citation

```bibtex
@article{yin2026factorforcing,
  title   = {Factor Forcing: Distillation Beyond Teacher Matching for Streaming Talking Avatars},
  author  = {Yin, Zhizhuo and Wang, Yuyang and Hui, Pan},
  journal = {arXiv preprint arXiv:2612.10571},
  year    = {2026}
}
```

If you find this project useful, a star on the [repository](https://github.com/Williamy946/Factor-Forcing)
is appreciated.

## License

Apache-2.0. The models build on Wan2.1 and Wan2.2 and inherit their licenses; please
review them before commercial use.

## Star History

<a href="https://star-history.com/#Williamy946/Factor-Forcing&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Williamy946/Factor-Forcing&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Williamy946/Factor-Forcing&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Williamy946/Factor-Forcing&type=Date" width="600" />
  </picture>
</a>
