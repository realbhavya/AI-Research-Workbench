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


class CNNShapes(nn.Module):
    """8x8 picture -> which shape: horizontal line, vertical line, cross or square."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
        self.head = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.head(x.flatten(1))


class LSTMRecall(nn.Module):
    """Reads six 0/1 values one at a time and answers with the first one."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(1, 8, batch_first=True)
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class GRURecall(nn.Module):
    """The same task as LSTMRecall, with a GRU."""

    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(1, 8, batch_first=True)
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1])


def _shape_pictures() -> Tuple[torch.Tensor, torch.Tensor, list]:
    def blank() -> torch.Tensor:
        return torch.zeros(1, 8, 8)

    groups = [[], [], [], []]
    for k in range(8):
        img = blank(); img[0, k, :] = 1; groups[0].append((img, f"horizontal line, row {k}"))
        img = blank(); img[0, :, k] = 1; groups[1].append((img, f"vertical line, column {k}"))
    for r in (2, 3, 5):
        for c in (2, 4, 5):
            img = blank(); img[0, r, c - 2:c + 3] = 1; img[0, r - 2:r + 3, c] = 1
            groups[2].append((img, f"cross at {r},{c}"))
    for r in (0, 1, 3):
        for c in (0, 2, 3):
            img = blank(); img[0, r:r + 5, c] = 1; img[0, r:r + 5, c + 4] = 1
            img[0, r, c:c + 5] = 1; img[0, r + 4, c:c + 5] = 1
            groups[3].append((img, f"square at {r},{c}"))
    # one of each in turn, so any first few samples show every shape
    order = [(g, groups[g][i]) for i in range(9) for g in range(4) if i < len(groups[g])]
    return torch.stack([s[0] for _, s in order]), torch.tensor([g for g, _ in order]), [s[1] for _, s in order]


def _recall_sequences() -> Tuple[torch.Tensor, torch.Tensor, list]:
    bits = [[(n >> (5 - i)) & 1 for i in range(6)] for n in range(64)]
    bits = [bits[(n * 37) % 64] for n in range(64)]  # mixed order
    x = torch.tensor(bits, dtype=torch.float32).unsqueeze(-1)
    return x, torch.tensor([b[0] for b in bits]), ["".join(map(str, b)) for b in bits]


SHAPE_MODELS = {
    "cnn_shapes": (CNNShapes, _shape_pictures, [1, 8, 8], 4, 0.02, 250),
    "lstm_recall": (LSTMRecall, _recall_sequences, [6, 1], 2, 0.03, 250),
    "gru_recall": (GRURecall, _recall_sequences, [6, 1], 2, 0.03, 250),
}
EVAL_NOTE = ("Scored on the training data, which here is every possible input: it shows what an edit "
             "breaks, not how well the model generalises to new data.")
TOY_KEYS = ("xor_mlp", "mod_add_mlp", *SHAPE_MODELS)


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
            "eval_note": EVAL_NOTE,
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
            "eval_note": EVAL_NOTE,
        }
        return model, meta

    if model_key in SHAPE_MODELS:
        cls, data, shape, classes, lr, steps = SHAPE_MODELS[model_key]
        model = cls()
        inputs, targets, labels = data()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(model(inputs), targets).backward()
            opt.step()
        model.eval()
        return model, {
            "task": "multiclass_classification",
            "arch_family": f"toy_{model_key}",
            "input_dim": int(inputs[0].numel()),
            "input_shape": shape,
            "output_dim": classes,
            "eval_inputs": inputs,
            "eval_targets": targets,
            "sample_labels": labels,
            "default_prompt": None,
            "eval_note": EVAL_NOTE,
        }

    raise ValueError(f"Unknown built-in toy model: '{model_key}'.")
