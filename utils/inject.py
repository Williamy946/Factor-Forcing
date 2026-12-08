import torch
from peft import LoraConfig, inject_adapter_in_model

def slice_audio_by_windows(audio, s, e, block=4):
    # audio: (B, F, C), windows: [s:e)
    a_s = 0 if s == 0 else 1 + block * (s - 1)
    a_e = 1 if e <= 1 else 1 + block * (e - 1)
    return audio[:, a_s:a_e, :]

SLICE_RULES = {
    "audio_emb": lambda t, s, e: slice_audio_by_windows(t, s, e, block=4),  # 1,4,4,4...
    "y":         lambda t, s, e: t[:, :, s:e, ...],                         # 1,1,1,1...
}

def critic_audio_window(audio, start_frame, end_frame, block=4):
    """Audio rows for a STANDALONE (re-encoded) window of latent frames
    [start_frame, end_frame), in the 1 + 4*(f-1) = 4f-3 row convention.

    Why not just slice_audio_by_windows: that rule returns 4f rows for any
    window that does not start at frame 0 (the reference-prefill row is
    dropped), and the backbone's TRAINING path pads unconditionally
    (causal_model._forward_train prepends 3 copies of row 0) precisely
    because it only ever trains on frame-0-anchored windows.  The DMAD critic
    re-encodes each block window from scratch, so it must be frame-0
    anchored too.  Collapsing the window's FIRST frame's 4 rows to their mean
    gives the single "reference" row the model then triples: same content,
    same temporal position, and the remaining frames keep all 4 rows each.
    """
    s = int(start_frame)
    e = int(end_frame)
    f = e - s
    assert f >= 1, (start_frame, end_frame)
    if s == 0:
        # already 1 + 4*(f-1): row 0 for frame 0, then 4 rows per later frame
        out = audio[:, 0:1 + block * (f - 1)]
    else:
        a_s = 1 + block * (s - 1)
        head = audio[:, a_s:a_s + block].mean(dim=1, keepdim=True)
        tail = audio[:, a_s + block:1 + block * (e - 1)]
        out = torch.cat([head, tail], dim=1)
    assert out.shape[1] == 1 + block * (f - 1), (out.shape, s, e)
    return out


def slice_conditional_dict(cond: dict, start_frame: int, end_frame: int, rules=SLICE_RULES):
    out = {}
    for k, v in cond.items():
        if v is None:
            out[k] = None
        elif k in rules:
            out[k] = rules[k](v, start_frame, end_frame)
        else:
            out[k] = v
    return out

def _apply_lora(model, cfg):
    print(f"Use LoRA: rank={cfg['lora_rank']}, alpha={cfg['lora_alpha']}")

    init_mode = cfg.get("init_lora_weights", None)
    if isinstance(init_mode, str) and init_mode.lower() == "kaiming":
        init_mode = True
    lora_config = LoraConfig(
        r=cfg["lora_rank"],
        lora_alpha=cfg["lora_alpha"],
        init_lora_weights=init_mode,
        target_modules=cfg["lora_target_modules"].split(","),
    )

    patched_model = inject_adapter_in_model(lora_config, model)
    if patched_model is not None:
        model = patched_model

    return model
