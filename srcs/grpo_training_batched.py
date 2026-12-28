"""Run the same GRPO training as grpo_training.py in independent batches.

The original per-trajectory torch.multinomial and torch.rand sampling is retained.
Batched vector-Jacobian products and parameter updates reduce CPU runtime.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call, vjp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

from grpo_training import RUN_ROOT, rollout_rng_seed, sequence_log_probs
from transformer import Config, Model

LEVELS = (30, 60, 90)
KL_STRENGTHS = (0.025, 0.1, 0.4)
LEARNING_RATES = {'sgd': 0.01, 'adamw': 0.0001}
CORRECT_IDS = [1, 4, 7]
UPDATES = 400
STEPS = np.arange(0, UPDATES + 1, 25)


def load_model(path):
    model = Model(Config()).eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model


def simulate_batch(checkpoint, optimizer_name, beta, rng_seeds):
    model = load_model(checkpoint)
    inputs = torch.tensor([[3, 0], [3, 1], [3, 2]])
    count = len(rng_seeds)
    spec = [(name, p.shape, p.numel()) for name, p in model.named_parameters()]
    with torch.no_grad():
        ref_logp = sequence_log_probs(model(inputs))
        theta0 = torch.cat([p.flatten() for p in model.parameters()])
    theta = theta0.expand(count, -1).clone()
    if optimizer_name == 'adamw':
        moments = torch.zeros_like(theta)
        squares = torch.zeros_like(theta)
    params = {name: block.view(count, *shape)
              for (name, shape, _), block in zip(spec, theta.split([size for _, _, size in spec], dim=1))}
    policy = vmap(lambda p: sequence_log_probs(functional_call(model, p, (inputs,))))
    generators = [torch.Generator().manual_seed(seed) for seed in rng_seeds]
    lr = LEARNING_RATES[optimizer_name]
    history = []
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        for step in range(UPDATES + 1):
            lp, backward = vjp(policy, params)
            p = lp.exp()
            if step % 25 == 0:
                history.append(p[:, CORRECT_IDS].sum(dim=1).numpy())
            if step == UPDATES:
                break
            ids = torch.stack([torch.multinomial(row, 12, replacement=True, generator=g)
                               for row, g in zip(p, generators)])
            rewards = torch.stack([torch.rand(12, generator=g) for g in generators])
            advantages = (rewards - rewards.mean(dim=1, keepdim=True)) / (
                rewards.std(dim=1, correction=1, keepdim=True) + 1e-8)
            weights = torch.zeros_like(lp).scatter_add_(1, ids, advantages / 12)
            (grads,) = backward(-weights + beta * p * (1 + lp - ref_logp))
            grad = torch.cat([item.reshape(count, -1) for item in grads.values()], dim=1)
            if optimizer_name == 'sgd':
                theta.add_(grad, alpha=-lr)
            else:
                moments.lerp_(grad, 0.1)
                squares.mul_(0.999).addcmul_(grad, grad, value=0.001)
                denom = squares.sqrt().div_(float(np.sqrt(1 - 0.999 ** (step + 1)))).add_(1e-8)
                theta.addcdiv_(moments, denom, value=-lr / (1 - 0.9 ** (step + 1)))
    data = np.stack(history, axis=1)
    if data.shape != (count, len(STEPS)) or not np.isfinite(data).all():
        raise RuntimeError('Invalid correctness trajectories')
    buffers = dict(model.named_buffers())
    final_states = [{**{name: tensor[i].detach().clone() for name, tensor in params.items()},
                     **{name: tensor.detach().clone() for name, tensor in buffers.items()}}
                    for i in range(count)]
    return data, final_states


def run_batch(job):
    reference_dir, optimizer_name, level, beta, reference, offset, count = job
    torch.set_num_threads(1)
    suffix = '_adamw' if optimizer_name == 'adamw' else ''
    results_dir = RUN_ROOT / f'correctness_post_grpo_training{suffix}'
    checkpoint_dir = RUN_ROOT / f'checkpoints_post_grpo_training{suffix}' / f'x{level}_seed{reference:02d}_beta{beta}'
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rollout_ids = list(range(offset, offset + count))
    seeds = [rollout_rng_seed(level, reference, rollout_id) for rollout_id in rollout_ids]
    csv_paths = [results_dir / f'x{level}_seed{reference:02d}_beta{beta}_rollout{i:02d}.csv' for i in rollout_ids]
    model_paths = [checkpoint_dir / f'rollout_{i:02d}.pt' for i in rollout_ids]
    if all(c.exists() and m.exists() for c, m in zip(csv_paths, model_paths)):
        for path, seed in zip(csv_paths, seeds):
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if len(rows) != len(STEPS) or any(int(row['rng_seed']) != seed for row in rows):
                raise RuntimeError(f'Invalid existing trajectory: {path}')
        return optimizer_name, count, True
    checkpoint = reference_dir / f'x{level}_seed{reference:02d}.pt'
    curves, states = simulate_batch(checkpoint, optimizer_name, beta, seeds)
    for curve, state, csv_path, model_path, seed in zip(curves, states, csv_paths, model_paths, seeds):
        # Write each generated file atomically so interrupted batches can be retried.
        temp_model = model_path.with_suffix('.tmp')
        torch.save(state, temp_model)
        temp_model.replace(model_path)
        temp_csv = csv_path.with_suffix('.tmp')
        with temp_csv.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'correctness', 'rng_seed'])
            writer.writerows((int(step), float(value), seed) for step, value in zip(STEPS, curve))
        temp_csv.replace(csv_path)
    return optimizer_name, count, False


def serial_check(checkpoint, optimizer_name, beta, seed):
    model = load_model(checkpoint)
    inputs = torch.tensor([[3, 0], [3, 1], [3, 2]])
    with torch.no_grad():
        ref_logp = sequence_log_probs(model(inputs))
    lr = LEARNING_RATES[optimizer_name]
    if optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for step in range(UPDATES + 1):
        lp = sequence_log_probs(model(inputs))
        if step % 25 == 0:
            history.append(lp.detach().exp()[CORRECT_IDS].sum().item())
        if step == UPDATES:
            break
        optimizer.zero_grad()
        ids = torch.multinomial(lp.detach().exp(), 12, replacement=True, generator=generator)
        rewards = torch.rand(12, generator=generator)
        advantages = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-8)
        loss = -(advantages * lp[ids]).mean() + beta * (lp.exp() * (lp - ref_logp)).sum()
        loss.backward()
        optimizer.step()
    return np.array(history)


def smoke(reference_dir):
    torch.set_num_threads(1)
    for optimizer in LEARNING_RATES:
        for level in LEVELS:
            checkpoint = reference_dir / f'x{level}_seed00.pt'
            seed = rollout_rng_seed(level, 0, 0)
            batched, _ = simulate_batch(checkpoint, optimizer, 0.025, [seed, seed + 1])
            serial = serial_check(checkpoint, optimizer, 0.025, seed)
            diff = float(np.max(np.abs(batched[0] - serial)))
            print(f'{optimizer} {level}% same-seed check max difference={diff:.8g}', flush=True)
            if diff > 0.002:
                raise RuntimeError('Batched training diverges from the serial implementation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimizer', choices=['both', 'sgd', 'adamw'], default='both')
    parser.add_argument('--reference-dir', type=Path, default=Path('artifacts/checkpoints'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    reference_dir = args.reference_dir.resolve()
    if args.smoke:
        smoke(reference_dir)
        return
    optimizers = list(LEARNING_RATES) if args.optimizer == 'both' else [args.optimizer]
    jobs = [(reference_dir, optimizer, level, beta, ref, offset, min(args.batch_size, 64-offset))
            for level in LEVELS for beta in KL_STRENGTHS for ref in range(16)
            for offset in range(0, 64, args.batch_size) for optimizer in optimizers]
    start = time.monotonic()
    counts = {optimizer: 0 for optimizer in optimizers}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = [executor.submit(run_batch, job) for job in jobs]
        for done, future in enumerate(as_completed(pending), 1):
            optimizer, count, _ = future.result()
            counts[optimizer] += count
            if done % 24 == 0 or done == len(jobs):
                print(f'{done}/{len(jobs)} batches; {counts}; elapsed {time.monotonic()-start:.1f}s', flush=True)
    print('All independent trajectories completed.', flush=True)


if __name__ == '__main__':
    main()
