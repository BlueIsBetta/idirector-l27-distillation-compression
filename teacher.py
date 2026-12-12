"""Teacher model with soft labels for distillation."""
import math
import random


class Teacher:
    def __init__(self, hidden=8, seed=1):
        self.hidden = hidden
        rng = random.Random(seed)
        self.w1 = [[rng.uniform(-0.5, 0.5) for _ in range(hidden)] for _ in range(2)]
        self.b1 = [0.0] * hidden
        self.w2 = [[rng.uniform(-0.5, 0.5) for _ in range(2)] for _ in range(hidden)]
        self.b2 = [0.0, 0.0]

    def forward(self, x):
        h = [math.tanh(x[0] * self.w1[0][j] + x[1] * self.w1[1][j] + self.b1[j]) for j in range(self.hidden)]
        return [sum(h[j] * self.w2[j][k] for j in range(self.hidden)) + self.b2[k] for k in range(2)]

    def soft_labels(self, x, temperature=2.0):
        logits = self.forward(x)
        scaled = [z / temperature for z in logits]
        m = max(scaled)
        exps = [math.exp(z - m) for z in scaled]
        total = sum(exps)
        return [e / total for e in exps]

    def predict(self, x):
        logits = self.forward(x)
        return 0 if logits[0] >= logits[1] else 1

    def train(self, data, epochs=60, lr=0.1):
        for _ in range(epochs):
            for x, y in data:
                h = [math.tanh(x[0] * self.w1[0][j] + x[1] * self.w1[1][j] + self.b1[j]) for j in range(self.hidden)]
                logits = [sum(h[j] * self.w2[j][k] for j in range(self.hidden)) + self.b2[k] for k in range(2)]
                m = max(logits)
                exps = [math.exp(z - m) for z in logits]
                total = sum(exps)
                probs = [e / total for e in exps]
                grad = [probs[0] - (1 if y == 0 else 0), probs[1] - (1 if y == 1 else 0)]
                for j in range(self.hidden):
                    for k in range(2):
                        self.w2[j][k] -= lr * grad[k] * h[j]
                    dh = sum(grad[k] * self.w2[j][k] for k in range(2)) * (1 - h[j] * h[j])
                    self.w1[0][j] -= lr * dh * x[0]
                    self.w1[1][j] -= lr * dh * x[1]
                    self.b1[j] -= lr * dh
                for k in range(2):
                    self.b2[k] -= lr * grad[k]

    def size_bytes(self):
        return (2 * self.hidden + self.hidden + self.hidden * 2 + 2) * 8

    def parameter_count(self):
        return 2 * self.hidden + self.hidden + self.hidden * 2 + 2
