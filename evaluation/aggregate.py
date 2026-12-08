#!/usr/bin/env python3
"""Merge CelebV-HQ shards; require 300 clips, valid frames, and complete core metrics."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

REQUIRED_METRICS = ('csim', 'sync_conf', 'sync_dist', 'fid', 'fvd_i3d',
                    'identity_last_minus_first')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--label', default='')
    parser.add_argument('--expected', type=int, default=300)
    parser.add_argument('--pooled-frame', default='',
                        help='optional pooled full-frame FID/FVD JSON to replace per-clip fields')
    parser.add_argument('--pooled-lip', default='',
                        help='optional pooled tight-lip FID/FVD JSON to add lip metrics')
    parser.add_argument('--pooled-model', default='',
                        help='model key inside pooled JSON files; defaults to the sole eval model')
    args = parser.parse_args()
    rows = []
    for path in sorted(Path(args.eval_dir).glob('report_rank*.json')):
        rows.extend(json.loads(path.read_text())['segments'])
    unique = {}
    for row in rows:
        key = (int(row['seg']), row['model'])
        if key in unique:
            raise RuntimeError(f'duplicate row: {key}')
        unique[key] = row
    models = sorted({model for _, model in unique})
    result = {'label': args.label, 'eval_dir': args.eval_dir, 'n_rows': len(unique),
              'models': {}, 'protocol': {'generated_frames': 81, 'gt_frames': 80,
                                         'fps': 16, 'independent_dataset': f'CelebV-HQ {args.expected} clips',
                                         'required_metrics_per_clip': REQUIRED_METRICS}}
    for model in models:
        selected = [row for (seg, name), row in unique.items() if name == model]
        if len(selected) != args.expected:
            raise RuntimeError(f'{model}: expected {args.expected} clips, got {len(selected)}')
        expected_frames = 80 if model == 'gt' else 81
        bad_frames = [(row['seg'], row['metrics'].get('n_frames')) for row in selected
                      if row['metrics'].get('n_frames') != expected_frames]
        if bad_frames:
            raise RuntimeError(f'{model}: invalid frame counts: {bad_frames[:10]}')
        # FID/FVD against itself is not a meaningful GT generative score.
        required = tuple(key for key in REQUIRED_METRICS
                         if model != 'gt' or key not in ('fid', 'fvd_i3d'))
        for key in required:
            missing = [row['seg'] for row in selected
                       if not isinstance(row['metrics'].get(key), (int, float))
                       or not math.isfinite(row['metrics'][key])]
            if missing:
                raise RuntimeError(f'{model}: metric {key} missing/nonfinite for '
                                   f'{len(missing)} clips: {missing[:10]}')
        metrics = {}
        keys = sorted({key for row in selected for key, value in row['metrics'].items()
                       if isinstance(value, (int, float))})
        for key in keys:
            values = [row['metrics'][key] for row in selected
                      if isinstance(row['metrics'].get(key), (int, float))
                      and math.isfinite(row['metrics'][key])]
            metrics[key] = {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                            'n': len(values)}
        if 'av_offset' in keys:
            absolute_offsets = [abs(row['metrics']['av_offset']) for row in selected]
            metrics['av_offset_abs'] = {
                'mean': float(np.mean(absolute_offsets)),
                'median': float(np.median(absolute_offsets)), 'n': len(absolute_offsets)}
        result['models'][model] = {'n': len(selected), 'metrics': metrics}
    if args.pooled_frame or args.pooled_lip:
        target = args.pooled_model or (models[0] if len(models) == 1 else '')
        if not target:
            raise RuntimeError('--pooled-model is required when evaluating multiple models')
        metrics = result['models'][target]['metrics']
        def load_pooled(path):
            models_in_file = json.loads(Path(path).read_text())['models']
            if target in models_in_file:
                return models_in_file[target]
            if len(models_in_file) == 1:
                return next(iter(models_in_file.values()))
            raise RuntimeError(f'pooled model {target} not found in {path}')
        if args.pooled_frame:
            pooled = load_pooled(args.pooled_frame)
            for key, pooled_key in (('fid', 'fid_pooled'), ('fvd_i3d', 'fvd_pooled')):
                value = pooled[pooled_key]
                metrics[key] = {'mean': value, 'median': value, 'n': pooled['n_clips']}
        if args.pooled_lip:
            pooled = load_pooled(args.pooled_lip)
            for key, pooled_key in (('lip_fid', 'fid_pooled'), ('lip_fvd', 'fvd_pooled')):
                value = pooled[pooled_key]
                metrics[key] = {'mean': value, 'median': value, 'n': pooled['n_clips']}
        result['protocol']['fid_fvd_aggregation'] = 'pooled'
        result['protocol']['per_clip_fid_fvd'] = 'replaced by pooled values in this summary'
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(output)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
