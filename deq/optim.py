"""Adam, written out so the whole pipeline stays dependency-free."""

from __future__ import annotations

import numpy as np

from .mlp_deq import DEQParams


class Adam:
    def __init__(self, params: DEQParams, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = {n: np.zeros_like(getattr(params, n)) for n in params.names}
        self.v = {n: np.zeros_like(getattr(params, n)) for n in params.names}
        self.t = 0

    def step(self, grads: DEQParams):
        self.t += 1
        for n in self.p.names:
            g = getattr(grads, n)
            self.m[n] = self.b1 * self.m[n] + (1 - self.b1) * g
            self.v[n] = self.b2 * self.v[n] + (1 - self.b2) * g * g
            mhat = self.m[n] / (1 - self.b1**self.t)
            vhat = self.v[n] / (1 - self.b2**self.t)
            getattr(self.p, n)[...] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
