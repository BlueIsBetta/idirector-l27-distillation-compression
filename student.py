"""Smaller student model trained from teacher soft labels."""
import copy
import math
import random


class Student:
    def __init__(self, hidden=2, seed=2):
        self.hidden = hidden
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-0.5, 0.5) for _ in range(hidden)] for _ in range(2)]
        self.b1 = [0.0] * hidden
        self.w2 = [[rng.uniform(-0.5, 0.5) for _ in range(2)] for _ in range(hidden)]
        self.b2 = [0.0, 0.0]

    def forward(self, x):
        h = [math.tanh(x[0] * self.w1[0][j] + x[1] * self.w1[1][j] + self.b1[j]) for j in range(self.hidden)]
        return [sum(h[j] * self.w2[j][k] for j in range(self.hidden)) + self.b2[k] for k in range(2)]

    def predict(self, x):
        logits = self.forward(x)
        return 0 if logits[0] >= logits[1] else 1

    def _step(self, x, target, lr):
        h = [math.tanh(x[0] * self.w1[0][j] + x[1] * self.w1[1][j] + self.b1[j]) for j in range(self.hidden)]
        logits = [sum(h[j] * self.w2[j][k] for j in range(self.hidden)) + self.b2[k] for k in range(2)]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        total = sum(exps)
        probs = [e / total for e in exps]
        grad = [probs[0] - target[0], probs[1] - target[1]]
        for j in range(self.hidden):
            for k in range(2):
                self.w2[j][k] -= lr * grad[k] * h[j]
            dh = sum(grad[k] * self.w2[j][k] for k in range(2)) * (1 - h[j] * h[j])
            self.w1[0][j] -= lr * dh * x[0]
            self.w1[1][j] -= lr * dh * x[1]
            self.b1[j] -= lr * dh
        for k in range(2):
            self.b2[k] -= lr * grad[k]

    def train(self, data, epochs=80, lr=0.1):
        for _ in range(epochs):
            for x, y in data:
                self._step(x, [1 if y == 0 else 0, 1 if y == 1 else 0], lr)

    def train_distilled(self, data, teacher, epochs=80, lr=0.1, temperature=2.0, alpha=0.7):
        for _ in range(epochs):
            for x, y in data:
                soft = teacher.soft_labels(x, temperature=temperature)
                target = [
                    alpha * soft[0] + (1 - alpha) * (1 if y == 0 else 0),
                    alpha * soft[1] + (1 - alpha) * (1 if y == 1 else 0),
                ]
                self._step(x, target, lr)

    def snapshot(self):
        return {
            "w1": copy.deepcopy(self.w1),
            "b1": copy.deepcopy(self.b1),
            "w2": copy.deepcopy(self.w2),
            "b2": copy.deepcopy(self.b2),
        }

    def restore(self, snap):
        self.w1 = copy.deepcopy(snap["w1"])
        self.b1 = copy.deepcopy(snap["b1"])
        self.w2 = copy.deepcopy(snap["w2"])
        self.b2 = copy.deepcopy(snap["b2"])

    def size_bytes(self):
        return (2 * self.hidden + self.hidden + self.hidden * 2 + 2) * 8

    def parameter_count(self):
        return 2 * self.hidden + self.hidden + self.hidden * 2 + 2
