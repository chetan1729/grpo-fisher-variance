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
│   ├── spread_prediction.py
│   ├── spread_prediction_adamw.py
│   └── analysis.py
├── results/
│   ├── comparison.csv
│   ├── comparison_adamw.csv
│   ├── comparison_summary.csv
│   ├── comparison_summary_adamw.csv
│   ├── bootstrap_summary.csv
│   └── bootstrap_summary_adamw.csv
├── artifacts/                       # generated locally, ignored by Git
│   ├── checkpoints/
│   ├── checkpoints_adamw/
│   ├── checkpoints_post_grpo_training/
│   ├── checkpoints_post_grpo_training_adamw/
│   ├── correctness_post_grpo_training/
│   └── correctness_post_grpo_training_adamw/
├── requirements.txt
└── README.md
```

The comparison CSVs contain the endpoint measured-to-predicted variance ratio
for each fitted checkpoint. The summary CSVs report the mean ratio per
configuration. The bootstrap summaries contain the percentile confidence
intervals. The individual bootstrap replicates are retained locally
in results/ and ignored by Git.

## Usage

Run from the repository root in a Python environment with the dependencies
installed.

```bash
python -m pip install -r requirements.txt
python srcs/spread_prediction.py --learning_rate 0.01 --variance_steps 400
python srcs/spread_prediction_adamw.py --learning_rate 0.0001 --variance_steps 400
python srcs/analysis.py
```

The predictors require the fitted checkpoints under artifacts/checkpoints/
and the corresponding actual GRPO trajectory CSVs. These generated artifacts
are kept locally. The current fitting script writes to
artifacts/checkpoints_adamw/ and the current GRPO training script is configured
for AdamW using artifacts/checkpoints/. Before generating new results, use the
same fitted checkpoint files for the actual training and its prediction.
The SGD predictor reads artifacts/correctness_post_grpo_training/ and the
AdamW predictor reads artifacts/correctness_post_grpo_training_adamw/.
The training script can be configured for SGD by using torch.optim.SGD,
the SGD learning rate, and the matching output directories.

The summaries in results/ are the recorded experiment outputs. The local
approximations are intended to study correctness variance under random rewards.

## Author

Chetan Prakash
