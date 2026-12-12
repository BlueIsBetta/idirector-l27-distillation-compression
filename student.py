"""Student model: a much smaller MLP trained on teacher soft labels.

Distillation loss is cross-entropy against the teacher's temperature-
softened probabilities (plus a small hard-label term), scaled by T^2
as in Hinton et al. Deterministic full-batch gradient descent.
"""
import math

from teacher import TeacherModel, softmax

CONFIG = {"title": "Distillation Student Ladder L27", "hidden_dim": 4, "seed": 2702,
          "temperature": 2.0, "alpha_soft": 0.9,
          "labels": ["teacher", "student", "retention", "no-leakage", "compression", "rollback", "test"]}

class StudentModel(TeacherModel):
    """Same shape as the teacher, a fraction of the parameters."""

    def __init__(self, input_dim=12, hidden_dim=4, num_classes=4, seed=2702):
        super().__init__(input_dim, hidden_dim, num_classes, seed)

    def train_distill(self, xs, hard_labels, soft_labels, temperature=2.0,
                      alpha_soft=0.9, epochs=180, lr=0.5):
        """Train on train-split inputs only. Held-out data never enters here.

        Returns the final mean distillation loss.
        """
        n = len(xs)
        loss = None
        for _epoch in range(epochs):
            gw1 = [[0.0] * self.hidden_dim for _ in range(self.input_dim)]
            gb1 = [0.0] * self.hidden_dim
            gw2 = [[0.0] * self.num_classes for _ in range(self.hidden_dim)]
            gb2 = [0.0] * self.num_classes
            total_loss = 0.0
            for x, y, soft in zip(xs, hard_labels, soft_labels):
                h = self.hidden(x)
                logits = [sum(h[j] * self.w2[j][c] for j in range(self.hidden_dim))
                          + self.b2[c] for c in range(self.num_classes)]
                p_soft = softmax(logits, temperature)
                p_hard = softmax(logits, 1.0)
                total_loss += -sum(soft[c] * math.log(max(p_soft[c], 1e-12))
                                   for c in range(self.num_classes))
                # d loss / d logits: alpha * T * (p_soft - soft)
                #                    + (1 - alpha) * (p_hard - onehot)
                dlogits = []
                for c in range(self.num_classes):
                    grad = alpha_soft * temperature * (p_soft[c] - soft[c])
                    grad += (1.0 - alpha_soft) * (p_hard[c] - (1.0 if c == y else 0.0))
                    dlogits.append(grad / n)
                dh = [0.0] * self.hidden_dim
                for j in range(self.hidden_dim):
                    for c in range(self.num_classes):
                        gw2[j][c] += h[j] * dlogits[c]
                        dh[j] += dlogits[c] * self.w2[j][c]
                for c in range(self.num_classes):
                    gb2[c] += dlogits[c]
                for j in range(self.hidden_dim):
                    dz = dh[j] * (1.0 - h[j] * h[j])
                    gb1[j] += dz
                    for i in range(self.input_dim):
                        gw1[i][j] += x[i] * dz
            for i in range(self.input_dim):
                for j in range(self.hidden_dim):
                    self.w1[i][j] -= lr * gw1[i][j]
            for j in range(self.hidden_dim):
                self.b1[j] -= lr * gb1[j]
                for c in range(self.num_classes):
                    self.w2[j][c] -= lr * gw2[j][c]
            for c in range(self.num_classes):
                self.b2[c] -= lr * gb2[c]
            loss = total_loss / n
        return loss
