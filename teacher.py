"""Teacher model: the larger network the student learns from.

Pure-stdlib MLP (tanh hidden layer, softmax output). Deterministic
seeded init and full-batch training, so every run is reproducible.
"""
import math
import random

CONFIG = {"title": "Distillation Teacher", "input_dim": 12, "hidden_dim": 24,
          "num_classes": 4, "seed": 2701}


def softmax(logits, temperature=1.0):
    scaled = [z / temperature for z in logits]
    peak = max(scaled)
    exps = [math.exp(z - peak) for z in scaled]
    total = sum(exps)
    return [e / total for e in exps]


class TeacherModel:
    """Larger MLP. Soft labels at temperature T carry the dark knowledge."""

    def __init__(self, input_dim=12, hidden_dim=24, num_classes=4, seed=2701):
        rng = random.Random(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        scale1 = math.sqrt(2.0 / input_dim)
        scale2 = math.sqrt(2.0 / hidden_dim)
        self.w1 = [[rng.gauss(0, scale1) for _ in range(hidden_dim)]
                   for _ in range(input_dim)]
        self.b1 = [0.0] * hidden_dim
        self.w2 = [[rng.gauss(0, scale2) for _ in range(num_classes)]
                   for _ in range(hidden_dim)]
        self.b2 = [0.0] * num_classes

    def param_count(self):
        return (self.input_dim * self.hidden_dim + self.hidden_dim
                + self.hidden_dim * self.num_classes + self.num_classes)

    def ops_per_inference(self):
        """Multiply-accumulates per forward pass (latency proxy)."""
        return self.input_dim * self.hidden_dim + self.hidden_dim * self.num_classes

    def hidden(self, x):
        return [math.tanh(sum(x[i] * self.w1[i][j] for i in range(self.input_dim))
                          + self.b1[j]) for j in range(self.hidden_dim)]

    def logits(self, x):
        h = self.hidden(x)
        return [sum(h[j] * self.w2[j][c] for j in range(self.hidden_dim))
                + self.b2[c] for c in range(self.num_classes)]

    def predict_proba(self, x, temperature=1.0):
        return softmax(self.logits(x), temperature)

    def soft_labels(self, xs, temperature=2.0):
        """Teacher probabilities softened by temperature; rows sum to 1."""
        return [self.predict_proba(x, temperature) for x in xs]

    def predict(self, x):
        probs = self.predict_proba(x)
        return max(range(self.num_classes), key=lambda c: probs[c])

    def accuracy(self, xs, ys):
        correct = sum(1 for x, y in zip(xs, ys) if self.predict(x) == y)
        return correct / max(1, len(xs))

    def weights(self):
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    def set_weights(self, weights):
        self.w1 = [row[:] for row in weights["w1"]]
        self.b1 = list(weights["b1"])
        self.w2 = [row[:] for row in weights["w2"]]
        self.b2 = list(weights["b2"])
