import unittest

import torch
from loomia import Config, GPT
from loomia_train.rl import policy, reinforce_step


class TestRL(unittest.TestCase):
    def test_reward_increases_probability(self):
        torch.manual_seed(0)
        model = GPT(Config(d_model=16, n_head=2, n_layer=1, ffn_dim=32, ctx_len=16))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before = float(policy(model, "1+1=").probs[50].detach())
        loss, reward = reinforce_step(model, optimizer, "1+1=", 50, 4096)
        after = float(policy(model, "1+1=").probs[50].detach())
        self.assertGreater(reward, 0)
        self.assertGreater(after, before)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_multiple_answers_both_improve(self):
        torch.manual_seed(0)
        model = GPT(Config(d_model=16, n_head=2, n_layer=1, ffn_dim=32, ctx_len=16))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        tasks = [("1+1=", 50), ("2+2=", 52)]
        before = [float(policy(model, prompt).probs[target].detach()) for prompt, target in tasks]
        for _ in range(20):
            for prompt, target in tasks:
                reinforce_step(model, optimizer, prompt, target, 1024)
        after = [float(policy(model, prompt).probs[target].detach()) for prompt, target in tasks]
        self.assertGreater(after[0], before[0])
        self.assertGreater(after[1], before[1])
