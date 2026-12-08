"""Gradient-carrying B(4,1) rolling-window rollout for DMD training.

Mirrors the streaming window loop of AvatarForcingInferencePipeline but KEEPS
gradients through each per-window generator forward. Committed history and the
KV cache stay detached -- backprop only flows through the current window, the
"lightweight mixed-window backpropagation" used for DMD.

Two entry points:

- rollout_grad_windows: plain rollout, returns the committed (finalized) clean
  latents in order. Grad flows when called in a grad-enabled context. NOTE: a
  backward DEFERRED until after the full rollout is only valid without
  gradient checkpointing (the rolling KV cache is mutated in place by later
  windows, so checkpoint recompute would see the wrong cache state); and
  without checkpointing the saved window activations are far too large for
  training. Use it for no-grad rollouts (pass 1 / preview).

- rollout_dmd_backward: training pass. Rolls the same window plan and, right
  after each block is committed (before the clean-KV cache commit mutates the
  cache), immediately backprops  loss_scale * 0.5 * MSE(committed_f, target_f)
  through that window. Forward and (gradient-checkpointed) recompute then
  always see the same cache state, so this is safe WITH gradient
  checkpointing. Replay the same RNG state as the no-grad pass
  (torch.cuda.get/set_rng_state) to reproduce identical committed values.
"""
import torch

from utils.inject import slice_conditional_dict


def _roll_windows(pipe, noise, conditional_dict, n_blocks, initial_latent=None,
                  on_commit=None, start_block=0, noisy_cache=None,
                  num_windows=None, on_cache_commit=None, rng_generator=None):
    """Roll the B(4,1) window over n_blocks fresh blocks (ref prefill included).

    Args:
        pipe: AvatarForcingInferencePipeline (generator may require grad).
        noise: [B, n_blocks*4, 16, 60, 104] fresh noise for the new blocks.
        conditional_dict: full-length conditionals (prompt_embeds, audio_emb, y).
        n_blocks: total number of 4-frame blocks available (>=1).
        initial_latent: [B,1,16,60,104] ref VAE latent (style anchor), as in
            real inference (inference.py:165). REQUIRED for correct anchoring.
        on_commit: optional callback f(block_idx, denoised_pred[:, :nfpb]),
            invoked right after the committing window's forward, BEFORE the
            re-noise and the clean-KV cache commit (i.e. while the KV cache is
            still exactly what the forward saw). Use it for immediate backward.
        start_block: first window to run. Nonzero values resume from noisy_cache
            instead of resetting and prefilling the pipeline.
        noisy_cache: re-noised blocks carried over from the previous call.
        num_windows: optionally run only this many windows. This allows a live
            session to execute exactly the same window sequence incrementally.
        on_cache_commit: optional override f(frame_s, latents, cond, timestep)
            for the leftmost block's clean-KV commit (e.g. a KV refiner).

    Returns:
        committed: list of [B, 4, 16, 60, 104] latents, one per finalized
            block, in stream order. In a grad context each carries grad through
            the window it was refined in (leftmost position). Incremental calls
            also return the noisy_cache needed by the next window.
    """
    gen = pipe.generator
    bsz = noise.shape[0]
    device = noise.device
    nfpb = pipe.num_frame_per_block
    window_blocks = len(pipe.denoise_steps)

    prefix_frame = 1 if (pipe.independent_first_frame
                         and initial_latent is not None) else 0
    output_holder = torch.zeros(
        bsz, prefix_frame + n_blocks * nfpb, 16, 60, 104,
        device=device, dtype=noise.dtype)
    if start_block == 0:
        pipe._reset_or_init_caches(batch_size=bsz, dtype=noise.dtype, device=device)
        prefix_frame = pipe._prefill_cache_for_rolling(
            initial_latent=initial_latent, output=output_holder,
            conditional_dict=conditional_dict, batch_size=bsz, device=device)
    elif noisy_cache is None:
        raise ValueError('start_block > 0 requires the previous noisy_cache')

    window_num = n_blocks + window_blocks - 1
    if num_windows is not None:
        window_num = min(window_num, start_block + num_windows)
    if noisy_cache is None:
        noisy_cache = torch.zeros_like(output_holder)
    elif noisy_cache.shape[1] < output_holder.shape[1]:
        # A live call adds one block. Preserve the old re-noised history while
        # growing storage for the new block; old slots are never regenerated.
        grown = torch.zeros_like(output_holder)
        grown[:, :noisy_cache.shape[1]] = noisy_cache
        noisy_cache = grown
    committed = []

    for wi in range(start_block, window_num):
        sb = max(0, wi - window_blocks + 1)
        eb = min(n_blocks - 1, wi)
        frame_s = prefix_frame + sb * nfpb
        frame_e = prefix_frame + (eb + 1) * nfpb
        noise_e = frame_e - prefix_frame

        if wi < n_blocks:
            noisy_input = torch.cat(
                [noisy_cache[:, frame_s:frame_e - nfpb],
                 noise[:, noise_e - nfpb:noise_e]], dim=1)
        else:
            noisy_input = noisy_cache[:, frame_s:frame_e]

        blk_idx = torch.arange(sb, eb + 1, device=device)
        cur_timestep = (
            pipe.denoise_steps.to(device=device, dtype=torch.float32)[wi - blk_idx]
            .repeat_interleave(nfpb).unsqueeze(0).repeat(bsz, 1))
        cur_frames = frame_e - frame_s

        cond_window = slice_conditional_dict(conditional_dict, frame_s, frame_e)
        _, denoised_pred = gen(
            noisy_image_or_video=noisy_input,
            conditional_dict=cond_window,
            timestep=cur_timestep,
            kv_cache=pipe.kv_cache_clean,
            crossattn_cache=pipe.crossattn_cache,
            current_start=frame_s * pipe.frame_seq_length,
        )
        with torch.no_grad():
            output_holder[:, frame_s:frame_e] = denoised_pred

        # ---- finalize leftmost block (window wi commits block wi-W+1) ----
        f = wi - window_blocks + 1
        if 0 <= f < n_blocks:
            committed.append(denoised_pred[:, :nfpb])
            if on_commit is not None:
                # immediate backward point: cache state is still the one the
                # forward used (re-noise touches only noisy_cache; the clean-KV
                # commit below is what mutates the KV cache).
                on_commit(f, denoised_pred[:, :nfpb])

        # ---- re-noise non-final blocks with FRESH noise (detached) ----
        with torch.no_grad():
            for blk in range(sb, eb + 1):
                blk_ts = cur_timestep[
                    :, (blk - sb) * nfpb:(blk - sb + 1) * nfpb].mean().item()
                matches = torch.abs(pipe.denoise_steps - blk_ts) < 1e-4
                idx = torch.nonzero(matches, as_tuple=True)[0]
                if idx == len(pipe.denoise_steps) - 1:
                    continue
                next_ts = pipe.denoise_steps[idx + 1].to(device)
                out_s = prefix_frame + blk * nfpb
                out_e = out_s + nfpb
                flat_pred = denoised_pred.flatten(0, 1)
                if rng_generator is None:
                    fresh_noise = torch.randn_like(flat_pred)
                else:
                    fresh_noise = torch.randn(
                        flat_pred.shape, generator=rng_generator,
                        device=flat_pred.device, dtype=flat_pred.dtype)
                noisy_cache[:, out_s:out_e] = pipe.scheduler.add_noise(
                    flat_pred,
                    fresh_noise,
                    next_ts * torch.ones(
                        [bsz * cur_frames], device=device, dtype=torch.long),
                ).unflatten(0, denoised_pred.shape[:2])[
                    :, (blk - sb) * nfpb:(blk - sb + 1) * nfpb]

        # ---- commit leftmost block's clean KV (detached) ----
        with torch.no_grad():
            cache_timestep = torch.ones_like(cur_timestep) * pipe.args.context_noise
            cache_latents = denoised_pred[:, :nfpb].detach()
            cache_timestep = cache_timestep[:, :nfpb]
            cache_cond = slice_conditional_dict(
                conditional_dict, frame_s, frame_s + nfpb)
            if on_cache_commit is None:
                gen(
                    noisy_image_or_video=cache_latents,
                    conditional_dict=cache_cond,
                    timestep=cache_timestep,
                    kv_cache=pipe.kv_cache_clean,
                    crossattn_cache=pipe.crossattn_cache,
                    current_start=frame_s * pipe.frame_seq_length,
                    updating_cache=True,
                )
            elif 0 <= f < n_blocks:
                # The KV refiner runs once per finalized block, not at every
                # intermediate denoise stage. This matches kv_rollout.py and
                # also ensures its timestep is the block's final timestep.
                on_cache_commit(frame_s, cache_latents, cache_cond, cache_timestep)

    if num_windows is not None or start_block > 0:
        return committed, noisy_cache
    return committed


def rollout_grad_windows(pipe, noise, conditional_dict, n_blocks,
                         initial_latent=None, start_block=0, noisy_cache=None,
                         num_windows=None, on_commit=None, on_cache_commit=None,
                         rng_generator=None):
    """Plain rollout; returns committed [B,4,16,60,104] latents in order.

    Grad flows when called in a grad-enabled context (intended for no-grad
    use: DMD pass 1 and previews — call under torch.no_grad()). For the
    training backward use rollout_dmd_backward: deferring backward until
    after the full rollout is invalid with gradient checkpointing (later
    windows mutate the rolling KV cache in place, so checkpoint recompute
    would run against the wrong cache state) and infeasible without it
    (all window activations would have to be stored).
    """
    return _roll_windows(
        pipe, noise, conditional_dict, n_blocks, initial_latent=initial_latent,
        on_commit=on_commit, start_block=start_block, noisy_cache=noisy_cache,
        num_windows=num_windows, on_cache_commit=on_cache_commit,
        rng_generator=rng_generator)


@torch.enable_grad()
def rollout_dmd_backward(pipe, noise, conditional_dict, n_blocks,
                         initial_latent, target, loss_scale=1.0):
    """DMD generator backward pass (mutable-KV-cache safe).

    Rolls the same window plan as rollout_grad_windows and, immediately after
    each block f is committed (before the cache commit mutates the KV cache),
    backprops  loss_scale * 0.5 * MSE(committed_f, target[:, f*4:(f+1)*4])
    through that window. With identical RNG replay (caller snapshots/restores
    torch.cuda RNG around the no-grad pass) the committed values reproduce the
    no-grad pass exactly, so  sum_f loss  ==  loss_scale * 0.5 * MSE(x0, target).

    Args:
        target: [B, n_blocks*4, 16, 60, 104] detached regression target
            (DMD: sg(x0_fake - grad)).
        loss_scale: fold 1/n_blocks (and 1/accum) here so that the returned
            total equals the full-sequence scaled loss.

    Returns:
        (committed, loss_total): committed detached [B,4,16,60,104] blocks
            (graph already freed), and the summed scaled loss as a float.
    """
    nfpb = pipe.num_frame_per_block
    target = target.detach()
    committed, losses = [], []

    def on_commit(f, pred_f):
        tgt_f = target[:, f * nfpb:(f + 1) * nfpb]
        loss_f = 0.5 * torch.nn.functional.mse_loss(
            pred_f.float(), tgt_f.float()) * loss_scale
        loss_f.backward()
        # Keep the scalar on GPU. Calling .item() after every block forces a
        # full device synchronization; only the final logging value needs it.
        losses.append(loss_f.detach())
        committed.append(pred_f.detach())

    _roll_windows(pipe, noise, conditional_dict, n_blocks,
                  initial_latent=initial_latent, on_commit=on_commit)
    return committed, sum(losses).item()
