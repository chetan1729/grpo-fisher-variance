# GRPO Fisher Variance

A controlled study of whether the geometry of a fitted policy predicts the spread
of correctness across reinforcement-learning trajectories under random rewards.
The policy is a two-block Transformer with nine possible two-token responses.
Correctness is computed exactly by summing the probabilities of AB, BB and CB.

## Experiment

| Setting | Value |
| --- | --- |
| Starting correctness | 30%, 60%, 90% |
| Independently fitted checkpoints per level | 16 |
| Trajectories per checkpoint and KL coefficient | 64 |
| Responses per GRPO update | 12 |
| Updates | 400 (recorded every 25 updates, including step 0) |
| KL coefficients | 0.025, 0.1, 0.4 |
| SGD learning rate | 0.01 |
| AdamW learning rate | 0.0001 |
| AdamW betas and weight decay | (0.9, 0.999), 0 |

Rewards are sampled independently of correctness. The SGD prediction
uses a covariance recurrence in the eigenbasis of the starting Fisher
matrix. The AdamW prediction simulates approximate gradients and optimizer
moments using geometry from the starting checkpoint. Both are compared with
the measured variation in correctness across repeated training trajectories.

## Directory structure

```text
grpo-fisher-variance/
├── srcs/
│   ├── transformer.py
│   ├── initial_correctness_training.py
│   ├── grpo_training.py
│   ├── grpo_training_batched.py
│   ├── compare_frozen_forecasts.py
│   ├── spread_prediction.py
│   ├── spread_prediction_adamw.py
│   └── analysis.py
├── results/
│   ├── comparison.csv
│   ├── comparison_adamw.csv
│   ├── comparison_summary.csv
│   ├── comparison_summary_adamw.csv
│   ├── bootstrap_summary.csv
│   ├── bootstrap_summary_adamw.csv
│   └── independent_rollout_seeds/  # repeated experiments and frozen forecasts
├── artifacts/                       # generated locally, ignored by Git
│   ├── checkpoints/
│   ├── checkpoints_adamw/
│   ├── checkpoints_post_grpo_training/
│   ├── checkpoints_post_grpo_training_adamw/
│   ├── correctness_post_grpo_training/
│   ├── correctness_post_grpo_training_adamw/
│   └── independent_rollout_seeds/  # new per-trajectory data and model weights
├── requirements.txt
└── README.md
```

The comparison CSVs contain the endpoint measured-to-predicted variance ratio
for each fitted checkpoint. The summary CSVs report the mean ratio per
configuration. The bootstrap summaries contain the percentile confidence
intervals. The individual bootstrap replicates are retained locally
in results/ and ignored by Git.

## Independent-rollout-seed replication

A follow-up experiment uses the same fitted references, learning rates,
KL coefficients, and 400-update training settings, while assigning each
fitted checkpoint its own 64 rollout seeds. The seed schedule is fixed by
the starting correctness, reference ID, and rollout ID. The same schedule
is used across optimizer and KL settings to support matched comparisons.

The results are under results/independent_rollout_seeds/.
The original shared-seed summaries remain under results/.
Each new trajectory CSV records its RNG seed. Raw correctness histories and
final checkpoint weights are saved locally under
artifacts/independent_rollout_seeds/ and ignored by Git.

## Usage

Run from the repository root after installing the dependencies.

```bash
python -m pip install -r requirements.txt

# Validate the batched training against serial AdamW and SGD updates
python srcs/grpo_training_batched.py --smoke

# Capture the previous endpoint forecasts before running the replication
# (the tracked frozen forecast CSV is already included)
# python srcs/compare_frozen_forecasts.py capture

# Train both optimizers on the 48 fitted reference checkpoints
python srcs/grpo_training_batched.py --optimizer both

# Analyze measured correctness variance against the frozen forecasts
python srcs/compare_frozen_forecasts.py summarize
```

The batched training uses the same loss, sampling operations, optimizer
settings, and independently seeded random generators as the serial training
script, with vectorized model differentiation. The serial entry point is
also available through grpo_training.py with --optimizer sgd or --optimizer adamw.

The predictors require the original fitted checkpoints in
artifacts/checkpoints/. The initial-fitting script writes to
artifacts/checkpoints_adamw/ by default. Use the identical fitted checkpoint
files for both the actual training and the prediction.

The frozen_endpoint_forecasts.csv table recovers each earlier endpoint
prediction as the original measured variance divided by its recorded
measured-to-predicted variance ratio. This is possible because the fitted
checkpoints and optimizer settings have not changed. The file records a
SHA-256 hash of each checkpoint and the original variance and ratio. It
was captured before the independent-rollout training began. The new
bootstrap resamples trajectories independently within each selected reference,
conditioning on the fixed endpoint forecasts.

The comparison CSV files contain the endpoint predicted and measured
variance, standard deviations in percentage points, and variance ratios
for individual references. The comparison summaries report mean variance
ratios and the square root of the mean within-reference variance, with
bootstrap confidence intervals in the bootstrap summaries.

To recompute the forecast using the original prediction functions, run:

```bash
python srcs/spread_prediction.py --learning_rate 0.01 --variance_steps 400
python srcs/spread_prediction_adamw.py --learning_rate 0.0001 --variance_steps 400
```

These scripts run the covariance recurrence and the AdamW simulation,
respectively. The original shared-seed results can still be plotted with
analysis.py. The local approximations study correctness variance under
random rewards.

## Author

Chetan Prakash
