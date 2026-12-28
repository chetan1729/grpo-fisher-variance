"""Recover previously frozen endpoint forecasts and compare new trajectories.

The old ratio is V_measured / V_predicted. The fitted checkpoints and
optimizer settings are unchanged, so recover V_predicted from the previous
measured variance and ratio before the new runs.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from grpo_training import rollout_rng_seed

OUTPUT = Path('results/independent_rollout_seeds')
RUN_DIR = Path('artifacts/independent_rollout_seeds')
LEVELS = (30, 60, 90)
KL_STRENGTHS = (0.025, 0.1, 0.4)
OPTIMIZERS = ('sgd', 'adamw')
NBOOT = 10000


def suffix(optimizer):
    return '_adamw' if optimizer == 'adamw' else ''


def endpoint_matrix(directory, level, beta, check_seeds=False):
    data = np.empty((16, 64), dtype=np.float64)
    for ref in range(16):
        for rollout in range(64):
            path = directory / f'x{level}_seed{ref:02d}_beta{beta}_rollout{rollout:02d}.csv'
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if [int(row['step']) for row in rows] != list(range(0, 401, 25)):
                raise ValueError(f'Unexpected recorded steps: {path}')
            if check_seeds:
                expected = rollout_rng_seed(level, ref, rollout)
                if any(int(row['rng_seed']) != expected for row in rows):
                    raise ValueError(f'Wrong RNG seed: {path}')
            data[ref, rollout] = float(rows[-1]['correctness'])
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite endpoint values')
    return data


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(source):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'frozen_endpoint_forecasts.csv'
    if path.exists():
        raise FileExistsError(f'Frozen forecast file already exists: {path}')
    records = []
    for optimizer in OPTIMIZERS:
        tag = suffix(optimizer)
        old = pd.read_csv(source / 'results' / f'comparison{tag}.csv')
        directory = source / 'artifacts' / f'correctness_post_grpo_training{tag}'
        for level in LEVELS:
            for beta in KL_STRENGTHS:
                measured = endpoint_matrix(directory, level, beta).var(axis=1, ddof=1)
                ratios = old[(old.target_correctness == level) & (old.beta == beta)].sort_values('seed')
                if ratios.seed.tolist() != list(range(16)):
                    raise ValueError('Invalid original reference rows')
                predicted = measured / ratios.variance_ratio.to_numpy()
                if not np.all(np.isfinite(predicted) & (predicted > 0)):
                    raise ValueError('Invalid recovered forecast')
                for ref in range(16):
                    ckpt = source / 'artifacts/checkpoints' / f'x{level}_seed{ref:02d}.pt'
                    records.append(dict(optimizer=optimizer, target_correctness=level, beta=beta,
                                        seed=ref, predicted_variance=predicted[ref],
                                        old_measured_variance=measured[ref],
                                        old_variance_ratio=ratios.variance_ratio.iloc[ref],
                                        checkpoint_sha256=digest(ckpt)))
    pd.DataFrame(records).to_csv(path, index=False, float_format='%.17g')
    print(f'Frozen {len(records)} previously calculated endpoint predictions before new training.', flush=True)


def bootstrap(y, predicted, rng):
    refs = rng.integers(0, 16, size=(NBOOT, 16))
    draws = rng.integers(0, 64, size=(NBOOT, 16, 64))
    measured = y[refs[:, :, None], draws].var(axis=2, ddof=1)
    return (measured / predicted[refs]).mean(axis=1)


def summarize(reference_dir):
    forecasts = pd.read_csv(OUTPUT / 'frozen_endpoint_forecasts.csv', float_precision='round_trip')
    if len(forecasts) != 288:
        raise ValueError('Expected 288 frozen reference forecasts')
    rng = np.random.default_rng(20261228)
    for optimizer in OPTIMIZERS:
        tag = suffix(optimizer)
        comparisons, summaries, bootstraps, intervals = [], [], [], []
        for level in LEVELS:
            for beta in KL_STRENGTHS:
                frozen = forecasts[(forecasts.optimizer == optimizer) & (forecasts.target_correctness == level) & (forecasts.beta == beta)].sort_values('seed')
                for ref, row in enumerate(frozen.itertuples()):
                    if digest(reference_dir / f'x{level}_seed{ref:02d}.pt') != row.checkpoint_sha256:
                        raise ValueError('Reference checkpoint changed after forecast capture')
                predicted = frozen.predicted_variance.to_numpy()
                y = endpoint_matrix(RUN_DIR / f'correctness_post_grpo_training{tag}', level, beta, check_seeds=True)
                measured = y.var(axis=1, ddof=1)
                ratios = measured / predicted
                values = bootstrap(y, predicted, rng)
                lo, hi = np.quantile(values, [.025, .975])
                corr = np.corrcoef(y)[np.triu_indices(16, k=1)].mean()
                for ref in range(16):
                    comparisons.append(dict(target_correctness=level, beta=beta, seed=ref,
                                            variance_ratio=ratios[ref], predicted_variance=predicted[ref],
                                            measured_variance=measured[ref],
                                            predicted_sd_pp=100*np.sqrt(predicted[ref]),
                                            measured_sd_pp=100*np.sqrt(measured[ref])))
                summaries.append(dict(target_correctness=level, beta=beta,
                                      variance_ratio=ratios.mean(),
                                      predicted_sd_pp=100*np.sqrt(predicted.mean()),
                                      measured_sd_pp=100*np.sqrt(measured.mean()),
                                      mean_endpoint_correlation=corr, references=16,
                                      trajectories_per_reference=64, distinct_rollout_seeds=1024))
                intervals.append(dict(target_correctness=level, beta=beta, mean=values.mean(),
                                      ci_lower=lo, ci_upper=hi))
                bootstraps.extend(dict(target_correctness=level, beta=beta, iteration=i,
                                       bootstrap_variance_ratio=value) for i, value in enumerate(values))
                print(f'{optimizer} {level}% KL={beta:g} ratio={ratios.mean():.3f}, CI=[{lo:.3f}, {hi:.3f}], '
                      f'pred SD={100*np.sqrt(predicted.mean()):.2f}, measured SD={100*np.sqrt(measured.mean()):.2f}, '
                      f'correlation={corr:.3f}', flush=True)
        for stem, rows in [('comparison', comparisons), ('comparison_summary', summaries),
                           ('bootstrap_summary', intervals), ('bootstrap_comparison_summary', bootstraps)]:
            pd.DataFrame(rows).to_csv(OUTPUT / f'{stem}{tag}.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['capture', 'summarize'])
    parser.add_argument('--source-root', type=Path, default=Path('.'))
    parser.add_argument('--reference-dir', type=Path, default=Path('artifacts/checkpoints'))
    args = parser.parse_args()
    if args.mode == 'capture':
        capture(args.source_root.resolve())
    else:
        summarize(args.reference_dir.resolve())


if __name__ == '__main__':
    main()
