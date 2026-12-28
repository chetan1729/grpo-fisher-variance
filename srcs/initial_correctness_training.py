import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer import Model, Config
import argparse
import random
from pathlib import Path

def initial_correctness(x: float):
    ## First token will have uniform probability i.e. 0.33 A, B, C
    ## Second token will have probability defined as per this relation
    return [(1-x)/2, x, (1-x)/2]


def calculate_correctness(probs: torch.Tensor):
    ## probs -> [3, 2, 3]
    first_prob = probs[0, 0, :] ## P(A), P(B), P(C)
    second_prob = probs[:, 1, 1] ## P(B|A), P(B|B), P(B|C)
    correctness = (first_prob * second_prob).sum()
    return correctness

def fit_error(inputs: torch.Tensor, model: Model, target_correctness: float):
    model.eval()
    with torch.no_grad():
        probs = model(inputs).softmax(dim=-1)
        
    first_prob = probs[0, 0, :, None] ## P(A), P(B), P(C) [3, 1]
    second_prob = probs[:, 1, :] ## P(B|A), P(B|B), P(B|C) ... [3, 3]
    joint_prob = (first_prob * second_prob) # [3, 3]
    target_joint_prob = joint_prob.new_tensor(initial_correctness(target_correctness)) / 3 # [3]
    correctness_error = abs(joint_prob[:, 1].sum().item() - target_correctness)
    max_response_error = (joint_prob - target_joint_prob).abs().max().item()
    return correctness_error, max_response_error

def loss_function(logit: torch.tensor, target_correctness: float):
    log_p = logit.log_softmax(dim=-1) ## [3, 2, 3] log of softmax probabilities 
    target = log_p.new_tensor(initial_correctness(target_correctness)) ## [3]
    first_loss = -(log_p[:, 0] * (1/3)).sum(dim=-1).mean()
    second_loss = -(log_p[:, 1] * target).sum(dim=-1).mean()
    loss = first_loss + second_loss
    return loss

def train(target_correctness: float, steps: int, lr: float, seed: int):
    torch.manual_seed(seed)
    model = Model(Config())
    inputs = torch.tensor([[3, 0], [3, 1], [3, 2]]) ## All first tokens will <BOS> A/B/C dimensions: [3, 2]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0,
        eps=1e-8
    )
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        logit = model(inputs)
        loss = loss_function(logit, target_correctness)
        loss.backward()
        optimizer.step()


    ## Check whether model fits the correctness or not
    correctness_error, max_response_error = fit_error(inputs, model, target_correctness)
    tolerance = 0.001
    if correctness_error >= tolerance or max_response_error >= tolerance:
        for attempts in range(5):
            for _ in range(steps):
                    optimizer.zero_grad()
                    logit = model(inputs)
                    loss = loss_function(logit, target_correctness)
                    loss.backward()
                    optimizer.step()
            correctness_error, max_response_error = fit_error(inputs, model, target_correctness)
            if correctness_error >= tolerance and max_response_error >= tolerance:
                break
    
    if correctness_error >= tolerance or max_response_error >= tolerance:
        raise RuntimeError(
            f"Checkpoint fit failed for target {target_correctness:.0%}, seed {seed:02d}. "
            f"Total correctness error = {correctness_error:.6f}. "
            f"Maximum response probability error = {max_response_error:.6f}. "
            f"Both errors must be below {tolerance:.3f}."
        )

    checkpoint_dir = Path("artifacts/checkpoints_adamw")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    level = round(target_correctness * 100)
    path = checkpoint_dir / f"x{level}_seed{seed:02d}.pt"
    torch.save(model.state_dict(), path)

def main():
    parser = argparse.ArgumentParser(description="Initial Correctness pipeline")
    parser.add_argument("--steps", type=int, default=400)
    #parser.add_argument("--target_correctness", type=float, default=0.03)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    args = parser.parse_args()

    ## We have three correctness levels i.e. 30, 60, 90% and for each correctness we have to train 16 trajectories.
    correctnesses = [0.30, 0.60, 0.90]
    for target_correctness in correctnesses:
        for seed in range(16):
            train(target_correctness, args.steps, args.learning_rate, seed)

if __name__=="__main__":
    main()