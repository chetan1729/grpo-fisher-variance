"""Plot independent-seed correctness SD with pointwise bootstrap intervals.

The pointwise SD intervals resample the fitted references, and for the
measured spread independently resample 64 entire trajectories per selected
reference. The prediction intervals resample references conditional on the
frozen per-reference forecast. Endpoint ratio CIs are the recorded intervals
from the original independent-seed comparison.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

LEVELS = (30, 60, 90)
BETAS = (0.025, 0.1, 0.4)
STEPS = np.arange(0, 401, 25)
BOOTSTRAPS = 10000
COLORS = {'measured': '#0E7378', 'predicted': '#C16B25'}
MUTED = '#5A6875'


def read_trajectories(directory, level, beta):
    values = np.empty((16, 64, len(STEPS)))
    seed_set = set()
    for ref in range(16):
        for rollout in range(64):
            path = directory / f'x{level}_seed{ref:02d}_beta{beta}_rollout{rollout:02d}.csv'
            with path.open() as f:
                rows = list(csv.DictReader(f))
            np.testing.assert_array_equal([int(r['step']) for r in rows], STEPS)
            seeds = {int(r['rng_seed']) for r in rows}
            if len(seeds) != 1 or seed_set.intersection(seeds):
                raise ValueError(f'Duplicate or inconsistent rollout seed: {path}')
            seed_set.update(seeds)
            values[ref, rollout] = [float(r['correctness']) for r in rows]
    if len(seed_set) != 1024 or not np.isfinite(values).all():
        raise ValueError('Incorrect trajectory inputs')
    return values


def read_forecasts(path, optimizer, level, beta):
    if path.is_dir():
        variances, differences = [], []
        for ref in range(16):
            with np.load(path / f'{optimizer}_x{level}_ref{ref:02d}_kl{beta:g}.npz') as data:
                variances.append(data['variance'])
                differences.append(float(data['endpoint_relative_difference']))
        return np.stack(variances), differences
    data = pd.read_csv(path, float_precision='round_trip')
    selected = data[(data.optimizer == optimizer) & (data.target_correctness == level) & (data.beta == beta)]
    selected = selected.sort_values(['seed', 'step'])
    if len(selected) != 16*17:
        raise ValueError(f'Incomplete prediction curve CSV: {optimizer}, {level}, {beta}')
    return selected.predicted_variance.to_numpy().reshape(16, 17), selected.groupby('seed').endpoint_relative_difference.first().tolist()


def spread_bootstrap(y, prediction, rng):
    """Resample whole trajectories, with an independent draw per reference."""
    measured_sd = 100 * np.sqrt(y.var(axis=1, ddof=1).mean(axis=0))
    predicted_sd = 100 * np.sqrt(prediction.mean(axis=0))
    measured_samples = np.empty((BOOTSTRAPS, 17))
    predicted_samples = np.empty((BOOTSTRAPS, 17))
    for start in range(0, BOOTSTRAPS, 128):
        count = min(128, BOOTSTRAPS - start)
        refs = rng.integers(0, 16, size=(count, 16))
        draws = rng.integers(0, 64, size=(count, 16, 64))
        measured_var = y[refs[:, :, None], draws].var(axis=2, ddof=1)
        measured_samples[start:start+count] = 100 * np.sqrt(measured_var.mean(axis=1))
        predicted_samples[start:start+count] = 100 * np.sqrt(prediction[refs].mean(axis=1))
    return (measured_sd, predicted_sd,
            np.quantile(measured_samples, [.025, .975], axis=0),
            np.quantile(predicted_samples, [.025, .975], axis=0))


def endpoint_table(results):
    rows = []
    for optimizer, suffix in [('sgd', ''), ('adamw', '_adamw')]:
        summary = pd.read_csv(results / f'comparison_summary{suffix}.csv')
        ci = pd.read_csv(results / f'bootstrap_summary{suffix}.csv')
        frame = summary.merge(ci, on=['target_correctness', 'beta'], validate='one_to_one')
        frame['optimizer'] = optimizer
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def configure_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#A9B3BB', 'axes.labelcolor': '#273B4A',
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.titleweight': 'bold', 'axes.titlesize': 12,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'grid.color': '#DFE5E9', 'grid.linewidth': 0.7,
    })


def plot_spread(curves, endpoint, optimizer, output):
    fig, axes = plt.subplots(3, 3, figsize=(12.4, 9.8), sharex=True)
    fig.subplots_adjust(left=.09, right=.97, top=.77, bottom=.10, hspace=.44, wspace=.31)
    title = 'SGD' if optimizer == 'sgd' else 'AdamW'
    settings = 'Learning rate 0.01' if optimizer == 'sgd' else 'Learning rate 0.0001 · betas (0.9, 0.999) · weight decay 0'
    fig.text(.09, .955, f'{title} | Predicted vs. measured correctness spread', fontsize=21, weight='bold', color='#22384B')
    fig.text(.09, .918, f'Two-block Transformer · {settings}', color=MUTED, fontsize=11)
    fig.text(.09, .893, '16 fitted references · 64 distinct rollout seeds per reference and KL setting', color=MUTED, fontsize=11)
    handles = [Line2D([0], [0], color=COLORS['measured'], lw=2.2, label='Measured SD'),
               Line2D([0], [0], color=COLORS['predicted'], ls='--', lw=2, label='Predicted SD'),
               Patch(facecolor=COLORS['measured'], alpha=.18, label='Measured 95% bootstrap interval'),
               Patch(facecolor=COLORS['predicted'], alpha=.15, label='Predicted 95% bootstrap interval')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.085, .865), frameon=False,
               ncol=2, fontsize=10, columnspacing=2.2, handlelength=2.7)
    for i, beta in enumerate(BETAS):
        for j, level in enumerate(LEVELS):
            ax = axes[i,j]
            panel = curves[(curves.optimizer == optimizer) & (curves.target_correctness == level) & (curves.beta == beta)]
            panel = panel.sort_values('step')
            for name, linestyle in [('predicted','--'), ('measured','-')]:
                ax.fill_between(panel.step, panel[f'{name}_ci_low_pp'], panel[f'{name}_ci_high_pp'],
                                color=COLORS[name], alpha=.15 if name == 'predicted' else .20, linewidth=0)
                ax.plot(panel.step, panel[f'{name}_sd_pp'], color=COLORS[name],
                        ls=linestyle, lw=2.0 if name == 'predicted' else 2.2)
            match = endpoint[(endpoint.optimizer == optimizer) & (endpoint.target_correctness == level) & (endpoint.beta == beta)].iloc[0]
            ax.set_title(f'{level}% initial · KL {beta:g}', loc='left', color='#22384B')
            ax.set(xlim=(0,400), ylim=(0,None), xticks=[0,100,200,300,400])
            ax.grid(axis='y', alpha=.9)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel('Correctness SD (pp)')
            if i == 2:
                ax.set_xlabel('GRPO update')
            ax.text(.98,.06, f'Variance ratio at 400: {match.variance_ratio:.3f}',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=8.7,
                    color='#475968', bbox=dict(facecolor='white', alpha=.8, edgecolor='none', pad=2))
    fig.text(.09, .025, 'Pointwise 95% intervals (10,000 bootstrap replicates). Predicted intervals condition on frozen forecasts. Variance ratio = measured / predicted.',
             fontsize=9.5, color=MUTED)
    fig.savefig(output / f'{optimizer}_correctness_sd.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path,default=Path('.'))
    parser.add_argument('--forecasts',type=Path,required=True,
                        help='Folder of per-reference NPZ forecasts or exported reference forecast CSV')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--optimizer',choices=('sgd','adamw','both'),default='both')
    args=parser.parse_args()
    root=args.repo_root.resolve()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    figures=output/'figures'
    figures.mkdir(exist_ok=True)
    endpoint=endpoint_table(root/'results/independent_rollout_seeds')
    configure_style()
    selected=['sgd','adamw'] if args.optimizer=='both' else [args.optimizer]
    curve_rows, forecast_rows=[],[]
    for optimizer in selected:
        rng=np.random.default_rng(20261229)
        suffix='_adamw' if optimizer=='adamw' else ''
        for level in LEVELS:
            for beta in BETAS:
                y=read_trajectories(root/'artifacts/independent_rollout_seeds'/f'correctness_post_grpo_training{suffix}',level,beta)
                v, errors=read_forecasts(args.forecasts,optimizer,level,beta)
                if v.shape != (16,17) or np.any(v<0):
                    raise ValueError('Unexpected forecast shape or negative variance')
                m,p,mb,pb=spread_bootstrap(y,v,rng)
                e=endpoint[(endpoint.optimizer==optimizer)&(endpoint.target_correctness==level)&(endpoint.beta==beta)].iloc[0]
                np.testing.assert_allclose([m[-1],p[-1]],[e.measured_sd_pp,e.predicted_sd_pp],rtol=1e-10)
                for i,step in enumerate(STEPS):
                    curve_rows.append(dict(optimizer=optimizer,target_correctness=level,beta=beta,step=step,
                                           measured_sd_pp=m[i],predicted_sd_pp=p[i],
                                           measured_ci_low_pp=mb[0,i],measured_ci_high_pp=mb[1,i],
                                           predicted_ci_low_pp=pb[0,i],predicted_ci_high_pp=pb[1,i]))
                    for ref in range(16):
                        forecast_rows.append(dict(optimizer=optimizer,target_correctness=level,beta=beta,seed=ref,step=step,
                                                  predicted_variance=v[ref,i],endpoint_relative_difference=errors[ref]))
                print(f'{optimizer} {level}% KL {beta:g}: bootstrap curves ready',flush=True)
        plot_spread(pd.DataFrame(curve_rows),endpoint,optimizer,figures)
    # Save curves for reproducibility and later re-plotting.
    file_tag='' if args.optimizer=='both' else '_'+args.optimizer
    pd.DataFrame(curve_rows).to_csv(output/f'correctness_sd_curves{file_tag}.csv',index=False)
    pd.DataFrame(forecast_rows).to_csv(output/f'forecast_variances_by_reference{file_tag}.csv',index=False)


if __name__=='__main__':
    main()
