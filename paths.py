"""Single source of truth for every filesystem location the code touches.

A fresh clone runs without editing any file: each location is an environment
variable with a repo-relative default. Point the variables at your own
directories when you keep weights or data outside the checkout.

    FF_WEIGHTS_DIR   pretrained weights                (default: <repo>/ckpts)
    FF_DATA_DIR      training data and caches          (default: <repo>/data)
    FF_OUTPUT_DIR    checkpoints and previews          (default: <repo>/outputs)
    FF_CACHE_DIR     per-segment derived tensors       (default: <data>/cache)
    FF_EVAL_WEIGHTS  SyncNet / Inception / I3D weights (default: <weights>)
"""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def _path(env_name, default):
    return os.path.abspath(os.environ.get(env_name) or default)


WEIGHTS_DIR = _path("FF_WEIGHTS_DIR", os.path.join(ROOT, "ckpts"))
DATA_DIR = _path("FF_DATA_DIR", os.path.join(ROOT, "data"))
OUTPUT_DIR = _path("FF_OUTPUT_DIR", os.path.join(ROOT, "outputs"))
CACHE_DIR = _path("FF_CACHE_DIR", os.path.join(DATA_DIR, "cache"))
EVAL_WEIGHTS_DIR = _path("FF_EVAL_WEIGHTS", os.path.join(WEIGHTS_DIR, "eval"))

# ---- backbone / teacher weights -------------------------------------------
# Causal 1.3B student initialised from the bidirectional Wan2.1-T2V-1.3B.
WAN21_T2V_1_3B = _path(
    "FF_WAN21_T2V_1_3B", os.path.join(WEIGHTS_DIR, "Wan2.1-T2V-1.3B"))
# Wan2.1 VAE (z=16, stride (4,16,16)): 81 pixel frames <-> 21 latents at 60x104.
WAN21_VAE = _path(
    "FF_WAN21_VAE", os.path.join(WAN21_T2V_1_3B, "Wan2.1_VAE.pth"))
# UMT5-XXL text encoder and its tokenizer.
UMT5_CKPT = _path(
    "FF_UMT5_CKPT",
    os.path.join(WAN21_T2V_1_3B, "models_t5_umt5-xxl-enc-bf16.pth"))
UMT5_TOKENIZER = _path(
    "FF_UMT5_TOKENIZER", os.path.join(WAN21_T2V_1_3B, "google", "umt5-xxl"))
# In-house causal student checkpoint that seeds both stages (backbone + LoRA +
# additive audio adaptor). Produced by the reference ODE warmup run.
BACKBONE_INIT = _path(
    "FF_BACKBONE_INIT", os.path.join(WEIGHTS_DIR, "student_init.pt"))
# Stage-1 checkpoint: factor-supervised ODE warmup (adaptor + LoRA deltas).
WARMUP_CKPT = _path(
    "FF_WARMUP_CKPT",
    os.path.join(WEIGHTS_DIR, "warmup_phaseB_step005000_final.pt"))
# Final student after stage-2 distribution matching distillation.
DMD_CKPT = _path("FF_DMD_CKPT", os.path.join(WEIGHTS_DIR, "dmd_final.pt"))
# Frozen generative teacher (Wan2.2-S2V-14B) and its 5B sibling.
TEACHER_CKPT = _path(
    "FF_TEACHER_CKPT", os.path.join(WEIGHTS_DIR, "Wan2.2-S2V-14B"))
WAN22_TI2V_5B = _path(
    "FF_WAN22_TI2V_5B", os.path.join(WEIGHTS_DIR, "Wan2.2-TI2V-5B"))
# Wan2.2 VAE used by the Wan2.2 5B/14B configs (not the student path).
WAN22_VAE = _path("FF_WAN22_VAE", os.path.join(WEIGHTS_DIR, "Wan2.2_VAE.pth"))
WAV2VEC = _path(
    "FF_WAV2VEC", os.path.join(WEIGHTS_DIR, "wav2vec2-base-960h"))

# ---- latent factor proxies (LFPs) -----------------------------------------
# Per-frame latent encoder used as the lip proxy's pretrained trunk. Optional
# at inference: a trained lip proxy checkpoint already carries these weights.
LFP_BACKBONE = _path(
    "FF_LFP_BACKBONE", os.path.join(WEIGHTS_DIR, "lfp_backbone.pt"))
# Lip-sync proxy: latent visual SyncNet (1.31 GB).
LIP_PROXY_CKPT = _path(
    "FF_LIP_PROXY_CKPT", os.path.join(WEIGHTS_DIR, "lfp_lip_sync.pt"))
# Identity proxy: per-latent residual ArcFace encoder (3.64 GB).
IDENTITY_PROXY_CKPT = _path(
    "FF_IDENTITY_PROXY_CKPT", os.path.join(WEIGHTS_DIR, "lfp_identity.pt"))

# ---- training data --------------------------------------------------------
# Root holding `latents*/seg_XXXXX.pt` and `media/seg_XXXXX/{ref.jpg,audio.wav}`.
PAIRS = _path("FF_PAIRS", os.path.join(DATA_DIR, "pairs"))
# Precomputed audio embedding + reference latent per segment.
META_CACHE = _path("FF_META_CACHE", os.path.join(CACHE_DIR, "pairs_meta"))
# Reference-frame face boxes and per-segment conditioning statistics.
REF_CACHE = _path("FF_REF_CACHE", os.path.join(CACHE_DIR, "ref"))
# ArcFace identity tracks: GT (source frames) and Teacher (generated frames).
GT_IDENTITY = _path("FF_GT_IDENTITY", os.path.join(CACHE_DIR, "identity_gt"))
TEACHER_IDENTITY = _path(
    "FF_TEACHER_IDENTITY", os.path.join(CACHE_DIR, "identity_teacher"))
# Tight-lip tracks and SyncNet embeddings for the lip proxy.
TEACHER_LIP = _path("FF_TEACHER_LIP", os.path.join(CACHE_DIR, "lip_teacher"))
GT_SYNC = _path("FF_GT_SYNC", os.path.join(CACHE_DIR, "sync_gt"))
# CelebV-HQ evaluation clips (media/seg_XXXXX + cache/seg_XXXXX.pt).
EVAL_ROOT = _path("FF_EVAL_ROOT", os.path.join(DATA_DIR, "celebvhq"))

# ---- evaluation weights ---------------------------------------------------
SYNCNET_CKPT = _path(
    "FF_SYNCNET_CKPT", os.path.join(EVAL_WEIGHTS_DIR, "syncnet_v2.model"))
INCEPTION_CKPT = _path(
    "FF_INCEPTION_CKPT",
    os.path.join(EVAL_WEIGHTS_DIR, "inception-2015-12-05.pt"))
I3D_CKPT = _path("FF_I3D_CKPT", os.path.join(EVAL_WEIGHTS_DIR, "i3d_torchscript.pt"))
# Probe/debug decoder only; never used for reported numbers.
TAEHV_CKPT = _path("FF_TAEHV_CKPT", os.path.join(EVAL_WEIGHTS_DIR, "taew2_1.pth"))

# ---- runtime --------------------------------------------------------------
PROMPT = ("A medium close-up shot from a static camera captures a person "
          "speaking to the camera, natural expression and head movement, "
          "clear facial features, soft even lighting, talking head video.")


def ensure(*directories):
    """Create output directories; weights and data are never created here."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
