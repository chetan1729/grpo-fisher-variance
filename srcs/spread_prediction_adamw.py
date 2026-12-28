import torch
import torch.nn as nn
from pathlib import Path
import pandas as pd
import argparse
from typing import Dict
from typing import Tuple
import math

from transformer import Model, Config
from grpo_training import sequence_log_probs # type: ignore
from functools import lru_cache

from initial_correctness_training import calculate_correctness

def calculate_score_before_grpo_training (target_correctness: int, seed: int, beta: float):
    """
    Return four quantities:
    1. p0 = response probabilities p0(y) [9]
    2. scores0 = Gradients ∇(log(p0(y))) w.r.t model.parameters() [9, 17440]
    3. w0 = Probability weighted score rows i.e. (√p0) * scores0 
    4. g0 = Gradient of total correctness w.r.t model.parameters() i.e. p0 (AB) * scores0[AB] + p(BB) * scores0[BB] + p(CB) * scores0[CB] [17440]
    """
    checkpoints = Path("artifacts/checkpoints")
    ckpt_path = checkpoints / f"x{target_correctness}_seed{seed:02d}.pt"
    inputs = torch.tensor([[3, 0], [3, 1], [3, 2]])

    model = Model(Config())
    model.load_state_dict(
        torch.load (
            ckpt_path,
            map_location="cpu",
            weights_only=True
        )
    )
    model.double()

    params = tuple(model.parameters())
    log_p0 = sequence_log_probs(model(inputs)) # [9]
    p0 = log_p0.detach().exp() # [9]

    rows = []
    for i in range(len(log_p0)):
        grads = torch.autograd.grad(
            log_p0[i], params, retain_graph=i < len(log_p0) - 1 ## Retain the graph till each response's gradient is not calculated.
        )
        rows.append(torch.cat([grad.flatten() for grad in grads]))
    scores0 = torch.stack(rows) # [9, 17440]
    w0 = p0.sqrt()[:, None] * scores0 # [9, 17440]

    correct_ids = [1, 4, 7] ## AA, AB, AC, BA, BB, BC, CA, CB, CC --> Correct ids = AB, BB, CB
    g0 = (p0[correct_ids][:, None] * scores0[correct_ids]).sum(dim=0) ## [17440]
    return p0, scores0, w0, g0

@lru_cache(maxsize=None)
def predict_sgd_variance_before_grpo_training_adamw (target_correctness: int, seed: int, beta: float, learning_rate: float, variance_steps: int):
    p0, scores0, w0, g0 = calculate_score_before_grpo_training(target_correctness, seed, beta)
    rng = torch.Generator().manual_seed(seed)
    correct_ids = [1, 4, 7]
    c0 = p0[correct_ids].sum()
    if torch.backends.mps.is_available():
        device, dtype, batch_size = "mps", torch.float32, 64
    else:
        device, dtype, batch_size = "cpu", torch.float64, 16

    scores = scores0.to(device, dtype=dtype)
    g = g0.to(device, dtype=dtype)
    kl_scale = (beta * p0).to(device, dtype=dtype)
    num_simulations = 2048
    
    all_histories = []
    for start in range(0, num_simulations, batch_size):
        count = min(batch_size, num_simulations - start)

        # Prepare the response samples and random rewards on the CPU.
        # There is one group of 12 per simulated trajectory per update.
        num_groups = variance_steps * count
        sampled_ids = torch.multinomial(
            p0.expand(num_groups, -1), 12, replacement=True, generator=rng
        )
        rewards = torch.rand((num_groups, 12), dtype=p0.dtype, generator=rng)
        advantages = (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, correction=1, keepdim=True) + 1e-8)
        weights = torch.zeros((num_groups, 9), dtype=p0.dtype)
        weights.scatter_add_(1, sampled_ids, advantages / 12)
        weights = weights.reshape(variance_steps, count, 9).to(device, dtype=dtype)

        # One row of delta, m, and v per simulated trajectory.
        delta = torch.zeros(
            (count, g.numel()), 
            device=device, 
            dtype=dtype
        )
        m = torch.zeros_like(delta)
        v = torch.zeros_like(delta)
        history = [torch.zeros(count, device=device, dtype=dtype)]

        for step in range(1, variance_steps + 1):
            # Equivalent to -a @ scores0 + beta * (delta @ w0.T) @ w0.
            coefficients = (delta @ scores.T) * kl_scale - weights[step - 1]
            grad = coefficients @ scores

            m.lerp_(grad, 0.1)
            v.mul_(0.999).addcmul_(grad, grad, value=0.001)

            denom = v.sqrt().div_(math.sqrt(1 - 0.999**step)).add_(1e-8)
            delta.addcdiv_(m, denom, value=-learning_rate / (1 - 0.9**step))

            if step % 25 == 0 or step == variance_steps:
                history.append(delta @ g)

        # Compute the final variance in float64 on the CPU.
        correctness = torch.stack(history, dim=1).cpu().double() + c0
        all_histories.append(correctness)

    simulated = torch.cat(all_histories, dim=0)
    return simulated.var(dim=0, correction=1)


def calculate_variance_post_grpo_training(target_correctness: float, seed: int, beta: float, learning_steps: float, variance_steps: int):
    results_dir = Path("artifacts/independent_rollout_seeds/correctness_post_grpo_training_adamw")
    curves = []

    for rollout in range(64):
        path = results_dir / f"x{target_correctness}_seed{seed:02d}_beta{beta}_rollout{rollout:02d}.csv"
        df = pd.read_csv(path)
        curves.append(torch.tensor(df["correctness"].to_numpy(), dtype=torch.float64))

    correctness = torch.stack(curves) # [64, 17]
    ## Variance at each step from step 25 to 400
    return correctness.var(dim=0, correction=1) # [17]

def compare (target_correctness: int, seed: int, beta: float, learning_rate: float, variance_steps: int):
    predicted_variance = predict_sgd_variance_before_grpo_training_adamw(target_correctness, seed, beta, learning_rate, variance_steps)
    measured_variance = calculate_variance_post_grpo_training(target_correctness, seed, beta, learning_rate, variance_steps)
    measured_sd = 100 * measured_variance.sqrt()
    predicted_sd = 100 * predicted_variance.sqrt()
    variance_ratio = measured_variance[-1] / predicted_variance[-1]
    return variance_ratio

def calculate_bootstrap_variance (target_correctness: int, beta: float, learning_rate: float, variance_steps, correctness_dp: Dict[Tuple[int, float, int, int], float]):
    results_dir = Path("artifacts/independent_rollout_seeds/correctness_post_grpo_training_adamw")
    sampled_checkpoints = torch.randint(0, 16, (16, )).numpy()
    variance_ratios = []
    for seed in sampled_checkpoints:
        sampled_rollouts = torch.randint(0, 64, (64,)).numpy()
        curves = []
        for rollout_seed in sampled_rollouts:
            if not (target_correctness, beta, seed, rollout_seed) in correctness_dp:
                ## Only open the file with (correctness, beta, seed, rollout_seed) at once.
                path = results_dir / f"x{target_correctness}_seed{seed:02d}_beta{beta}_rollout{rollout_seed:02d}.csv"
                df = pd.read_csv(path)
                correctness_dp[(target_correctness, beta, seed, rollout_seed)] = torch.tensor(df["correctness"].to_numpy(), dtype=torch.float64)[-1]
            curves.append(correctness_dp[(target_correctness, beta, seed, rollout_seed)])

        correctness = torch.stack(curves)
        measured_variance = correctness.var(dim=0, correction=1)
        predicted_variance = predict_sgd_variance_before_grpo_training_adamw(target_correctness, seed, beta, learning_rate, variance_steps)[-1]
        variance_ratios.append(measured_variance / predicted_variance)

    variance_ratios = torch.stack(variance_ratios)
    return variance_ratios.mean()

def main():
    parser = argparse.ArgumentParser("Description: For comparing measured and predicted variance")
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--variance_steps", type=int, default=400)

    args = parser.parse_args()
    output_dir = Path("results/independent_rollout_seeds")
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    for target_correctness in [30, 60, 90]:
        for beta in [0.025, 0.1, 0.4]:
            for seed in range(16):
                variance_ratio = compare(
                    target_correctness, 
                    seed, 
                    beta,
                    args.learning_rate,
                    args.variance_steps
                )
                history.append((target_correctness, beta, seed, variance_ratio.item()))

    df = pd.DataFrame(history, columns=["target_correctness", "beta", "seed", "variance_ratio"])

    df.to_csv(output_dir / "comparison_adamw.csv", index=False)
    summary = df.groupby(
        ["target_correctness", "beta"], as_index=False
    )["variance_ratio"].mean()

    summary.to_csv(output_dir / "comparison_summary_adamw.csv", index=False)

    bootstrap_history = []
    correctness_dp = {}

    for iteration in range(10000):
        for target_correctness in [30, 60, 90]:
            for beta in [0.025, 0.1, 0.4]:    
                bootstrap_variance_ratio = calculate_bootstrap_variance (target_correctness, beta, args.learning_rate, args.variance_steps, correctness_dp)
                bootstrap_history.append((target_correctness, beta, iteration, bootstrap_variance_ratio.item()))

    df = pd.DataFrame(
        bootstrap_history, 
        columns=["target_correctness", "beta", "iteration", "bootstrap_variance_ratio"]
    )     
    df.to_csv(output_dir / "bootstrap_comparison_summary_adamw.csv", index=False)
    bootstrap_summary = df.groupby(
        ["target_correctness", "beta"], as_index=False
    ).agg(
        mean=("bootstrap_variance_ratio", "mean"),
        ci_lower=("bootstrap_variance_ratio", lambda x: x.quantile(0.025)),
        ci_upper=("bootstrap_variance_ratio", lambda x: x.quantile(0.975))
    )
    bootstrap_summary.to_csv(output_dir / "bootstrap_summary_adamw.csv", index=False)

if __name__=="__main__":
    main()