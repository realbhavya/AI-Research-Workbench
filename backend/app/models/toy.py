from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class XORMLP(nn.Module):
    """2 -> 6 -> 6 -> 1 MLP trained on the XOR truth table."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 6)
        self.act1 = nn.Tanh()
        self.fc2 = nn.Linear(6, 6)
        self.act2 = nn.Tanh()
        self.fc3 = nn.Linear(6, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


class ModAddMLP(nn.Module):
    """10 -> 16 -> 16 -> 5 MLP trained on (a + b) mod 5 for multi-class KL diffs."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(10, 16)
        self.act1 = nn.GELU()
        self.fc2 = nn.Linear(16, 16)
        self.act2 = nn.GELU()
        self.fc3 = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


def build_toy_model(model_key: str) -> Tuple[nn.Module, Dict[str, Any]]:
    torch.manual_seed(42)

    if model_key == "xor_mlp":
        model = XORMLP()
        inputs = torch.tensor(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32
        )
        targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        model.train()
        for _ in range(500):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(inputs), targets)
            loss.backward()
            opt.step()
        model.eval()
        meta: Dict[str, Any] = {
            "task": "binary_classification",
            "arch_family": "toy_mlp_xor",
            "input_dim": 2,
            "output_dim": 1,
            "eval_inputs": inputs,
            "eval_targets": targets,
            "sample_labels": ["[0, 0]", "[0, 1]", "[1, 0]", "[1, 1]"],
            "default_prompt": None,
        }
        return model, meta

    if model_key == "mod_add_mlp":
        model = ModAddMLP()
        xs = []
        ys = []
        labels = []
        for a in range(5):
            for b in range(5):
                vec = torch.zeros(10, dtype=torch.float32)
                vec[a] = 1.0
                vec[5 + b] = 1.0
                xs.append(vec)
                ys.append((a + b) % 5)
                labels.append(f"({a} + {b}) mod 5")
        inputs = torch.stack(xs)
        targets = torch.tensor(ys, dtype=torch.long)
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        model.train()
        for _ in range(350):
            opt.zero_grad()
            loss = F.cross_entropy(model(inputs), targets)
            loss.backward()
            opt.step()
        model.eval()
        meta = {
            "task": "multiclass_classification",
            "arch_family": "toy_mlp_mod_add",
            "input_dim": 10,
            "output_dim": 5,
            "eval_inputs": inputs,
            "eval_targets": targets,
            "sample_labels": labels,
            "default_prompt": None,
        }
        return model, meta

    raise ValueError(f"Unknown built-in toy model: '{model_key}'.")
