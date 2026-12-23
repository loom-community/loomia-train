"""Single-byte REINFORCE with a group reward baseline."""

import torch
from torch.distributions import Categorical


def policy(model, prompt):
    device = next(model.parameters()).device
    ids = torch.tensor([list(prompt.encode("utf-8"))], device=device)
    return Categorical(logits=model(ids[:, -model.cfg.ctx_len:])[0, -1])


def reinforce_step(model, optimizer, prompt, target, group_size=64):
    distribution = policy(model, prompt)
    tokens = distribution.sample((group_size,))
    rewards = (tokens == target).float()
    advantages = rewards - rewards.mean()
    loss = -(advantages * distribution.log_prob(tokens)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(loss.detach()), float(rewards.mean())
