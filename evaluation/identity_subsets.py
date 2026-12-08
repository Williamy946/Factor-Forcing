#!/usr/bin/env python3
"""Teacher-forced warmup CSIM, identity drift and Identity LFP by data subset."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import paths

from evaluation import metrics as eval_af  # noqa: E402
from model.identity_arm import LatentIdentityArm  # noqa: E402
from utils.pairs_dataset import PairsDataset  # noqa: E402
from model.student import build_student, set_phase  # noqa: E402

PROMPT = paths.PROMPT
REQUIRED_LOGS = ['identity_absolute', 'identity_relative', 'identity_full_absolute',
                 'identity_full_traj', 'identity_total']


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def face_embeddings(frames_bgr, app):
    embeddings = np.zeros((len(frames_bgr), 512), dtype=np.float32)
    valid = np.zeros(len(frames_bgr), dtype=bool)
    for index, frame in enumerate(frames_bgr):
        faces = app.get(frame)
        if not faces:
            continue
        face = max(faces, key=lambda item: ((item.bbox[2] - item.bbox[0]) *
                                           (item.bbox[3] - item.bbox[1])))
        embedding = np.asarray(face.normed_embedding, dtype=np.float32)
        if embedding.shape == (512,) and np.isfinite(embedding).all() and np.linalg.norm(embedding) > 1e-8:
            embeddings[index] = embedding / np.linalg.norm(embedding)
            valid[index] = True
    return embeddings, valid


def similarity_metrics(embeddings, valid, reference):
    if not valid.any():
        raise RuntimeError('No valid face embeddings')
    reference = reference / np.linalg.norm(reference)
    similarities = (embeddings[valid] @ reference).astype(np.float64)
    first = similarities[:10]
    last = similarities[-10:]
    return {
        'csim': float(similarities.mean()),
        'identity_first10': float(first.mean()),
        'identity_last10': float(last.mean()),
        'identity_last_minus_first': float(last.mean() - first.mean()),
        'face_coverage': float(valid.mean()),
    }


def aggregate(rows):
    keys = ['csim', 'identity_first10', 'identity_last10', 'identity_last_minus_first',
            'face_coverage', 'gt_csim', 'gt_identity_first10', 'gt_identity_last10',
            'gt_identity_last_minus_first', 'identity_loss'] + REQUIRED_LOGS
    result = {'n': len(rows)}
    for key in keys:
        values = [row[key] for row in rows if key in row and np.isfinite(row[key])]
        result[key] = float(np.mean(values)) if values else None
        result[key + '_n'] = len(values)
    result['metrics_complete'] = all(result[key + '_n'] == len(rows) and len(rows) > 0
                                     for key in keys if key != 'face_coverage')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True,
                        help='JSON with subsets: name,pairs,latents_dir,allowlist?,segs?/limit?')
    parser.add_argument('--resume', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--save-videos', action='store_true')
    args = parser.parse_args()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text())
    if output.exists():
        report = json.loads(output.read_text())
        if report['resume'] != args.resume or report['config'] != config:
            raise RuntimeError('Existing report belongs to another config/checkpoint')
    else:
        report = {'resume': args.resume, 'config': config,
                  'protocol': 'official Wan VAE 81 decoded frames; metrics on 80 content frames; GT source ArcFace cache',
                  'syncnet': 'not used; idle/listening subsets are evaluated for identity only',
                  'rows': [], 'failed': [], 'summary': {}, 'audit_pass': False}
    completed = {(row['subset'], row['seg_id']) for row in report['rows']}
    if report.get('audit_pass'):
        print('IDENTITY_EVAL_ALREADY_COMPLETE', flush=True)
        return
    torch.set_grad_enabled(False)
    device = torch.device('cuda:0')
    pipe = build_student(device)
    set_phase(pipe, 'B')
    state = torch.load(args.resume, map_location='cpu', weights_only=False)
    model = pipe.generator.model
    model.audio_adaptor.load_state_dict(state['adaptor'])
    if 'backbone' in state:
        model.load_state_dict(state['backbone'], strict=False)
    elif 'lora' in state:
        model.load_state_dict(state['lora'], strict=False)
    else:
        raise KeyError('checkpoint has neither backbone nor lora')
    out = pipe.text_encoder([PROMPT])['prompt_embeds']
    prompt = out[0] if isinstance(out, list) else out
    prompt = prompt.to(device=device, dtype=torch.bfloat16)
    if prompt.dim() == 2:
        prompt = prompt.unsqueeze(0)
    del pipe.text_encoder
    torch.cuda.empty_cache()
    app = eval_af.get_face_app()
    if app is None:
        raise RuntimeError('InsightFace unavailable')
    identity_arm = LatentIdentityArm(device, config['identity_checkpoint'],
                                     absolute_weight=1.0, relative_weight=1.0)
    for subset in config['subsets']:
        root = Path(subset['pairs'])
        dataset = PairsDataset(device, latents_dir=subset['latents_dir'], root=str(root),
                               allowlist=subset.get('allowlist') or None)
        seg2idx = {int(name[4:-3]): index for index, name in enumerate(dataset.files)}
        if subset.get('segs'):
            segments = [int(value) for value in subset['segs']]
        else:
            segments = sorted(seg2idx)[:int(subset.get('limit', 5))]
        for seg in segments:
            key = (subset['name'], seg)
            if key in completed:
                continue
            report['failed'] = [failure for failure in report['failed']
                                if (failure['subset'], failure['seg_id']) != key]
            try:
                if seg not in seg2idx:
                    raise ValueError(f'seg {seg} not present in training/eval view')
                batch = dataset[seg2idx[seg]]
                condition = {'prompt_embeds': prompt, 'audio_emb': batch['audio_emb'], 'y': batch['y']}
                _, prediction = pipe.generator(batch['noisy'], condition, batch['t'])
                anchor_indices = identity_arm._seg(seg)[2].nonzero(as_tuple=False).flatten().tolist()
                late_anchor = not any(index < 10 for index in anchor_indices)
                identity_loss, logs = identity_arm.losses(
                    prediction[:, 1:], [seg], full_traj_weight=1.0, full_absolute_weight=1.0,
                    allow_late_anchor=True)
                if identity_loss is None or not torch.isfinite(identity_loss).all():
                    raise RuntimeError('missing or non-finite Identity LFP')
                decode_dtype = next(pipe.vae.model.parameters()).dtype
                pixels = pipe.vae.decode_to_pixel(prediction.to(decode_dtype), use_cache=False)[0]
                if pixels.shape != (81, 3, 480, 832):
                    raise RuntimeError(f'expected 81 decoded frames, got {pixels.shape}')
                rgb = np.rint(((pixels.float().clamp(-1, 1) + 1) / 2)
                              .permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
                student_embeddings, student_valid = face_embeddings(
                    np.ascontiguousarray(rgb[1:, :, :, ::-1]), app)
                gt = torch.load(os.path.join(paths.GT_IDENTITY, f'seg_{seg:05d}.pt'),
                                map_location='cpu', weights_only=False)
                reference = gt['emb_px'][0].float().numpy()
                if np.linalg.norm(reference) < 1e-8:
                    valid_indices = gt['valid_px'].nonzero(as_tuple=True)[0]
                    if not len(valid_indices):
                        raise RuntimeError('GT has no reference face')
                    reference = gt['emb_px'][int(valid_indices[0])].float().numpy()
                row = {'subset': subset['name'], 'seg_id': seg,
                       'decoded_frames': 81, 'content_frames': 80,
                       'identity_late_anchor': late_anchor,
                       'identity_loss': float(identity_loss)}
                row.update({key: float(logs[key]) for key in REQUIRED_LOGS})
                row.update(similarity_metrics(student_embeddings, student_valid, reference))
                gt_metrics = similarity_metrics(gt['emb_px'].numpy(), gt['valid_px'].numpy(), reference)
                row.update({'gt_' + key: value for key, value in gt_metrics.items()
                            if key != 'face_coverage'})
                if args.save_videos:
                    from torchvision.io import write_video
                    video_dir = output.parent / 'videos'
                    video_dir.mkdir(parents=True, exist_ok=True)
                    video = video_dir / f'{subset["name"]}_seg_{seg:05d}.mp4'
                    write_video(str(video), torch.from_numpy(rgb), fps=16)
                    row['video'] = str(video)
                report['rows'].append(row)
                print(f'IDENTITY_EVAL {subset["name"]} {seg} '
                      f'csim={row["csim"]:.6f} drift={row["identity_last_minus_first"]:.6f} '
                      f'loss={row["identity_loss"]:.6f}', flush=True)
                del batch, prediction, pixels, rgb, student_embeddings, student_valid
                torch.cuda.empty_cache()
            except Exception as error:
                report['failed'].append({'subset': subset['name'], 'seg_id': seg,
                                         'error': f'{type(error).__name__}: {error}'})
                print(f'IDENTITY_EVAL_FAIL {subset["name"]} {seg}: {error}', flush=True)
            for name in {item['name'] for item in config['subsets']}:
                report['summary'][name] = aggregate(
                    [row for row in report['rows'] if row['subset'] == name])
            requested = sum(len(subset.get('segs', [])) or int(subset.get('limit', 5))
                            for subset in config['subsets'])
            report['requested_rows'] = requested
            report['audit_pass'] = (not report['failed'] and len(report['rows']) == requested
                                    and all(value['metrics_complete'] for value in report['summary'].values()))
            atomic_json(output, report)
    print('IDENTITY_EVAL_COMPLETE', json.dumps(report['summary'], indent=2), flush=True)
    if not report['audit_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
