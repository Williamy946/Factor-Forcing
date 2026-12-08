"""Audio cross-attention adaptor for the AvatarForcing student (Phase A/B).

Teacher-style per-frame audio injection grafted onto CausalWanModel:
each video frame's tokens attend (cross-attn) to that frame's audio tokens,
residual-added after chosen transformer blocks. Output projections are
zero-initialised so the grafted model is bit-identical to ode_audio_init
at step 0 (ControlNet/IP-Adapter trick).

Audio token pipeline (per latent frame, AF rule gives 1 token for frame 0
and 4 for later frames):
    tokens (10752-d each) -> Linear(10752->dim) -> mean-pool per frame
    -> MLP expand to K tokens per frame -> per-frame cross-attn K/V.
"""
import torch
import torch.nn as nn


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).type_as(x) * self.weight


class _CrossAttn(nn.Module):
    """Simple multi-head cross-attention (flash/sdpa via F.scaled_dot_product_attention)."""

    def __init__(self, dim, heads=12):
        super().__init__()
        self.h = heads
        self.d = dim // heads
        self.norm_q = _RMSNorm(dim)
        self.norm_k = _RMSNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x, kv):
        b, s, c = x.shape
        n = kv.shape[1]
        q = self.norm_q(self.q(x)).view(b, s, self.h, self.d).transpose(1, 2)
        k = self.norm_k(self.k(kv)).view(b, n, self.h, self.d).transpose(1, 2)
        v = self.v(kv).view(b, n, self.h, self.d).transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).flatten(2))


class AudioXAttnAdaptor(nn.Module):
    """Per-frame audio cross-attention injected after selected blocks.

    inject_layers: block indices (into model.model.blocks) to inject after.
    K audio tokens per frame; zero-init output => identity at init.
    """

    def __init__(self, dim=1536, audio_dim=10752, k_tokens=4,
                 inject_layers=(4, 8, 12, 16, 20, 24, 28), heads=12):
        super().__init__()
        self.inject_layers = tuple(sorted(inject_layers))
        self.k = k_tokens
        self.audio_proj = nn.Linear(audio_dim, dim)
        self.frame_pool_expand = nn.ModuleDict({
            str(i): nn.Sequential(
                nn.Linear(dim, dim * k_tokens), nn.GELU(),
                nn.Linear(dim * k_tokens, dim * k_tokens))
            for i in self.inject_layers})
        self.xattn = nn.ModuleDict({
            str(i): _CrossAttn(dim, heads) for i in self.inject_layers})

    def _tokens_per_frame(self, audio_slice, f):
        """Pool audio rows for each latent frame.

        A rolling standalone block has exactly 4 rows per frame and no separate
        reference row. The full warmup sequence instead uses the AF convention
        1 + 4*(f-1): one reference row followed by 4 rows per later frame.
        """
        B, T, _ = audio_slice.shape
        x = self.audio_proj(audio_slice)                       # [B,T,dim]
        if T == 4 * f:
            # Self-forced rolling blocks: every frame owns four consecutive
            # rows. Do not treat the first row as a separate anchor, which would
            # shift all following audio rows and create a systematic AV offset.
            return x.view(B, f, 4, -1).mean(dim=2)             # [B,f,dim]
        # Full-sequence AF rule: frame 0 -> token 0; frame i>=1 ->
        # tokens 1+4*(i-1) .. 1+4*i-1. Keep the warmup/critic behavior intact.
        pooled = [x[:, 0:1]]
        idx = 1
        for _ in range(1, f):
            pooled.append(x[:, idx:idx + 4].mean(dim=1, keepdim=True))
            idx += 4
        pooled = torch.cat(pooled, dim=1)                      # [B,f,dim]
        return pooled

    def forward(self, block_idx, hidden, audio_slice, f):
        """hidden: [B, f*frame_seq, dim]; audio_slice: [B,T_a,audio_dim].
        Returns residual to add to hidden."""
        key = str(block_idx)
        B, S, C = hidden.shape
        fs = S // f
        base = self._tokens_per_frame(audio_slice, f)          # [B,f,dim]
        tok = self.frame_pool_expand[key](base)                # [B,f,k*dim]
        tok = tok.view(B, f, self.k, C)
        x = hidden.view(B * f, fs, C)
        kv = tok.view(B * f, self.k, C)
        out = self.xattn[key](x, kv)                           # zero-init o => 0
        return out.view(B, S, C)
