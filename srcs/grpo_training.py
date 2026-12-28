import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import argparse
import pandas as pd

from transformer import Model, Config
from initial_correctness_training import calculate_correctness

def sequence_log_probs(logit):
    log_p = logit.log_softmax(dim=-1) #[3, 2, 3]
    log_joint = log_p[0, 0, :, None] + log_p[:, 1, :] # [3, 3]
    ref_log_probs = log_joint.flatten()
    return ref_log_probs

BASE_ROLLOUT_SEEDS = {30: 2_000_000, 60: 1_000_000, 90: 3_000_000}
RUN_ROOT = Path("artifacts/independent_rollout_seeds")


def rollout_rng_seed(target_correctness: int, checkpoint_seed: int, rollout_id: int):
    return BASE_ROLLOUT_SEEDS[target_correctness] + checkpoint_seed * 64 + rollout_id


def grpo_training(model: Model, inputs: torch.Tensor, ref_log_probs: torch.Tensor, optimizer: torch.optim, beta: float, rng: int, grpo_steps: int, ckpt_dir: Path, rollout_id: int):
    correct_ids = [1, 4, 7]
    history = [(0, ref_log_probs.exp()[correct_ids].sum().item())]
    for step in range(1, grpo_steps+1):
        optimizer.zero_grad()
        log_probs = sequence_log_probs(model(inputs))
        sampled_ids = torch.multinomial (
            log_probs.detach().exp(),
            num_samples=12,
            replacement=True,
            generator=rng
        )
        rewards = torch.rand(12, generator=rng)

        advantages = (rewards - rewards.mean()) / (rewards.std(correction=1) + 1e-8) ## Sampled variance is used
        policy_loss = -(advantages * log_probs[sampled_ids]).mean()
        kl = (log_probs.exp() * (log_probs - ref_log_probs)).sum()
        loss = policy_loss +  beta * kl

        loss.backward()
        optimizer.step()   
        
        if step % 25 == 0 or step == grpo_steps:
            with torch.no_grad():
                correctness = sequence_log_probs(model(inputs)).exp()[correct_ids].sum().item()
            history.append((step, correctness)) 
    
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir/f"rollout_{rollout_id:02d}.pt")
    return history


def train(learning_rate: float, beta:float, grpo_steps: int, ckpt_path: Path, target_correctness: int, checkpoint_seed: int, rollout_id: int, optimizer_name: str):
    model = Model(Config())
    model.load_state_dict(
                torch.load (
                    ckpt_path,
                    map_location="cpu",
                    weights_only=True
                )
            )
    
    inputs = torch.tensor([[3, 0], [3, 1], [3, 2]])
    model.eval()
    with torch.no_grad():
        ref_log_probs = sequence_log_probs(model(inputs))
    
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate,
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
        )

    rng_seed = rollout_rng_seed(target_correctness, checkpoint_seed, rollout_id)
    rng = torch.Generator().manual_seed(rng_seed)
    suffix = "_adamw" if optimizer_name == "adamw" else ""
    ckpt_dir = RUN_ROOT / f"checkpoints_post_grpo_training{suffix}" / (
        f"x{target_correctness}_seed{checkpoint_seed:02d}_beta{beta}"
    )
    history = grpo_training(
        model, inputs, ref_log_probs, optimizer, beta, rng, grpo_steps,
        ckpt_dir, rollout_id,
    )
    results_dir = RUN_ROOT / f"correctness_post_grpo_training{suffix}"
    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history, columns=["step", "correctness"])
    df["rng_seed"] = rng_seed
    csv_path = results_dir / (f"x{target_correctness}_seed{checkpoint_seed:02d}_beta{beta}_rollout{rollout_id:02d}.csv")
    df.to_csv(csv_path, index=False)

def main():
    parser = argparse.ArgumentParser(description="GRPO Training Parser")
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="adamw")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--grpo_steps", type=int, default=400)
    args = parser.parse_args()
    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 0.01 if args.optimizer == "sgd" else 0.0001

    for correctness in [30, 60, 90]:
        for beta in [0.025, 0.1, 0.4]:
            for seed in range(16):
                for rollout_id in range(64):
                    train(
                        learning_rate,
                        beta, 
                        args.grpo_steps, 
                        f"artifacts/checkpoints/x{correctness}_seed{seed:02d}.pt",
                        correctness,
                        seed,
                        rollout_id,
                        args.optimizer,
                    )

if __name__=="__main__":
    main()