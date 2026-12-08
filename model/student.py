"""Student builder and checkpoint loader.

The student is a 1.3B causal Wan model with LoRA grafts and a grafted audio
cross-attention adaptor, initialised from a reference ODE-warmup checkpoint.

Phases control what is trainable:
  A  audio adaptor only (backbone, LoRA and the additive audio path frozen)
  B  + LoRA deltas
  C  + the whole causal backbone (the shared audio encoder stays frozen)

Usage:
    pipe = build_student(device, adaptor_layers=(4,8,12,16,20,24,28))
    load_student_checkpoint(pipe, "outputs/dmd/dmd_step001000_final.pt")
    set_phase(pipe, "B")
"""
import os

import torch
from omegaconf import OmegaConf

from model.adaptor import AudioXAttnAdaptor
from pipeline import AvatarForcingInferencePipeline
from utils.inject import _apply_lora

import paths

CKPT = paths.BACKBONE_INIT
CONFIG_DIR = os.path.join(paths.ROOT, "configs")


def load_config():
    cfg = OmegaConf.merge(
        OmegaConf.load(os.path.join(CONFIG_DIR, "default_config.yaml")),
        OmegaConf.load(os.path.join(CONFIG_DIR, "factorforcing.yaml")))
    return cfg


def build_student(device, adaptor_layers=(4, 8, 12, 16, 20, 24, 28),
                  ckpt=CKPT, dtype=torch.bfloat16):
    cfg = load_config()
    pipe = AvatarForcingInferencePipeline(cfg, device=device)
    state = torch.load(ckpt, map_location="cpu")
    pipe.generator.model = _apply_lora(pipe.generator.model, cfg["models"]["lora"])
    pipe.generator.load_state_dict(state["generator"])
    pipe = pipe.to(device=device, dtype=dtype)

    causal = pipe.generator.model          # CausalWanModel
    adaptor = AudioXAttnAdaptor(dim=causal.dim,
                                inject_layers=adaptor_layers).to(device=device, dtype=dtype)
    causal.audio_adaptor = adaptor
    return pipe


def load_student_checkpoint(pipe, checkpoint):
    """Load any student checkpoint format into an already-built pipeline.

    Supports the three formats this codebase writes/consumes:
      * base init  : {"generator": <full CausalWanModel state dict>}
      * warmup     : {"adaptor", "phase", "step", "lora" | "backbone"}
      * DMD        : {"generator": {"adaptor", "lora"}, "critic", "ema", "step"}
    Returns a dict describing what was loaded, so callers can print provenance.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = pipe.generator.model
    loaded = {"checkpoint": os.path.abspath(checkpoint)}

    def load_adaptor(values):
        model.audio_adaptor.load_state_dict(values)
        loaded["adaptor"] = len(values)

    def load_partial(values):
        missing, unexpected = model.load_state_dict(values, strict=False)
        loaded["partial_keys"] = len(values)
        loaded["unexpected"] = list(unexpected)

    if "generator" in state and isinstance(state["generator"], dict) and \
            "adaptor" not in state["generator"]:
        pipe.generator.load_state_dict(state["generator"])
        loaded["format"] = "base_init"
        loaded["generator_keys"] = len(state["generator"])
        return loaded

    if "generator" in state and "adaptor" in state["generator"]:
        loaded["format"] = "dmd"
        load_adaptor(state["generator"]["adaptor"])
        load_partial(state["generator"].get("lora", {}))
        loaded["step"] = state.get("step")
        return loaded

    if "adaptor" in state:
        loaded["format"] = "warmup"
        load_adaptor(state["adaptor"])
        load_partial(state.get("backbone") or state.get("lora") or {})
        loaded["step"] = state.get("step")
        loaded["phase"] = state.get("phase")
        return loaded

    raise ValueError(f"unrecognised student checkpoint format: {checkpoint}")


def set_phase(pipe, phase):
    causal = pipe.generator.model
    for _, p in causal.named_parameters():
        p.requires_grad = False
    if phase in ("A", "B", "C"):
        for _, p in causal.audio_adaptor.named_parameters():
            p.requires_grad = True
    if phase in ("B", "C"):
        for n, p in causal.named_parameters():
            if "lora_" in n:
                p.requires_grad = True
    if phase == "C":
        # full generator: everything except the frozen audio conditioning
        # tower (audio_encoder stays frozen -- it is a shared feature extractor,
        # not part of the generative mapping).
        for n, p in causal.named_parameters():
            if "audio_encoder" in n:
                continue
            p.requires_grad = True
    n_train = sum(p.numel() for p in causal.parameters() if p.requires_grad)
    print(f"[phase {phase}] trainable params: {n_train/1e6:.1f}M")
    return pipe
