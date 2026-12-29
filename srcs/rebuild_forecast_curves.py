"""Re-create 17-point checkpoint-0 forecasts using the original random stream.

AdamW uses the original MPS forecast's 64-row random group chunks and 2048
simulations. A fused Metal update accelerates the identical moment equations.
Every regenerated endpoint is checked against the prior frozen forecast.
"""
import argparse
from pathlib import Path
import sys
import os
import time

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'srcs'))
from spread_prediction import calculate_score_before_grpo_training, predict_sgd_variance_before_grpo_training

STEPS = 400
SIMULATIONS = 2048
LEVELS = (30, 60, 90)
BETAS = (0.025, 0.1, 0.4)
SHADER = '''
#include <metal_stdlib>
using namespace metal;
kernel void update_adam(device float* delta, device float* m, device float* v,
                        device const float* grad, constant float& rate,
                        constant float& inv_correction, constant uint& count,
                        uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float g = grad[i];
    m[i] += 0.1f * (g - m[i]);
    v[i] = 0.999f * v[i] + 0.001f * g * g;
    delta[i] += rate * m[i] / (sqrt(v[i]) * inv_correction + 1e-8f);
}
'''


def weights_for_reference(p0, ref, chunk_size=64):
    rng = torch.Generator().manual_seed(ref)
    chunks = []
    for start in range(0, SIMULATIONS, chunk_size):
        count = min(chunk_size, SIMULATIONS - start)
        groups = STEPS * count
        ids = torch.multinomial(p0.expand(groups, -1), 12, replacement=True, generator=rng)
        rewards = torch.rand((groups, 12), dtype=p0.dtype, generator=rng)
        adv = (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, correction=1, keepdim=True) + 1e-8)
        weights = torch.zeros((groups, 9), dtype=p0.dtype).scatter_add_(1, ids, adv / 12)
        chunks.append(weights.reshape(STEPS, count, 9))
    return torch.cat(chunks, dim=1).to('mps', dtype=torch.float32)


@torch.no_grad()
def simulate_adam(p0, scores0, g0, weights, beta, shader, tile):
    scores = scores0.to('mps', dtype=torch.float32)
    g = g0.to('mps', dtype=torch.float32)
    scale = (beta * p0).to('mps', dtype=torch.float32)
    c0 = p0[[1,4,7]].sum()
    histories = []
    for start in range(0, SIMULATIONS, tile):
        count = min(tile, SIMULATIONS - start)
        delta = torch.zeros((count, g.numel()), dtype=torch.float32, device='mps')
        m, v = torch.zeros_like(delta), torch.zeros_like(delta)
        history = [torch.zeros(count, device='mps', dtype=torch.float32)]
        tile_weights = weights[:, start:start+count].contiguous()
        for step in range(1, STEPS + 1):
            coefficients = (delta @ scores.T).mul_(scale).sub_(tile_weights[step - 1])
            grad = coefficients @ scores
            shader.update_adam(delta, m, v, grad, -0.0001/(1 - 0.9**step),
                               1 / ((1 - 0.999**step)**.5), delta.numel())
            if step % 25 == 0:
                history.append(delta @ g)
        histories.append(torch.stack(history, dim=1).cpu().double() + c0)
    return torch.cat(histories, dim=0).var(dim=0, correction=1).numpy()


def write_curve(path, variance, expected):
    relative = abs(variance[-1] / expected - 1)
    if relative > 0.002:
        raise ValueError(f'Forecast endpoint mismatch {relative:.4%} for {path.name}, expected {expected}, got {variance[-1]}')
    variance = variance.copy()
    variance[-1] = expected  # retain the exact frozen endpoint
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, variance=variance, endpoint_relative_difference=relative)
    return relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimizer', choices=('sgd', 'adamw', 'both'), default='both')
    parser.add_argument('--tile', type=int, default=2048)
    parser.add_argument('--output', type=Path, default=Path('artifacts/independent_rollout_seeds/forecast_curves'))
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    os.chdir(REPO)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    frozen = pd.read_csv(REPO/'results/independent_rollout_seeds/frozen_endpoint_forecasts.csv', float_precision='round_trip')
    look = {(r.optimizer, r.target_correctness, r.seed, r.beta): r.predicted_variance for r in frozen.itertuples()}
    start = time.monotonic()
    if args.optimizer in ('sgd','both'):
        for level in LEVELS:
            for ref in range(16):
                for beta in BETAS:
                    path = output / f'sgd_x{level}_ref{ref:02d}_kl{beta:g}.npz'
                    if path.exists():
                        continue
                    curve = predict_sgd_variance_before_grpo_training(level, ref, beta, 0.01, STEPS).numpy()
                    write_curve(path, curve, look['sgd',level,ref,beta])
        print('SGD curves available.', flush=True)
    if args.optimizer in ('adamw','both'):
        if not torch.backends.mps.is_available():
            raise RuntimeError('Mac GPU unavailable')
        shader = torch.mps.compile_shader(SHADER)
        done = 0
        for level in LEVELS:
            for ref in range(16):
                pending = [b for b in BETAS if not (output / f'adamw_x{level}_ref{ref:02d}_kl{b:g}.npz').exists()]
                done += 3 - len(pending)
                if not pending:
                    continue
                if args.test:
                    pending = pending[:1]
                p0, scores0, _, g0 = calculate_score_before_grpo_training(level, ref, 0.1)
                weights = weights_for_reference(p0, ref)
                for beta in pending:
                    t = time.monotonic()
                    curve = simulate_adam(p0, scores0, g0, weights, beta, shader, args.tile)
                    rel = write_curve(output / f'adamw_x{level}_ref{ref:02d}_kl{beta:g}.npz', curve, look['adamw',level,ref,beta])
                    done += 1
                    print(f'AdamW {done}/144 | {level}% ref {ref:02d}, KL {beta:g} | {time.monotonic()-t:.1f}s | endpoint error {rel:.5%} | elapsed {time.monotonic()-start:.1f}s', flush=True)
                    if args.test:
                        return
    print('Forecast reconstruction complete.', flush=True)


if __name__=='__main__':
    main()
