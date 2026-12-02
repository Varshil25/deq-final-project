"""Weight-tied unrolled baseline: the same layer applied K times.

This is the reference point the DEQ is argued against. It computes the same
function as a truncated forward solve, but it backpropagates through every one
of the K steps, so it must keep all K masks alive. That is the memory cost the
implicit gradient avoids, and measuring it is the point of this file.

Backpropagation is derived by hand here as well. With
    z_{k+1} = ReLU(z_k W^T + inj),  M_k = 1[a_k > 0]
the adjoint recursion running backwards from the output is
    u_{k-1} = (u_k * M_k) W
and each step contributes (u_k * M_k)^T z_{k-1} to dL/dW.
"""

from __future__ import annotations

import numpy as np

from .mlp_deq import DEQParams, softmax_cross_entropy


def forward(x, y, p: DEQParams, K=20):
    """Apply the tied layer K times, keeping every intermediate state."""
    inj = x @ p.U.T + p.b
    z = np.zeros((x.shape[0], p.W.shape[0]))

    zs = [z]            # z_0 .. z_K   — the memory the DEQ does not need
    masks = []          # M_1 .. M_K
    for _ in range(K):
        a = z @ p.W.T + inj
        z = np.maximum(a, 0.0)
        masks.append((a > 0).astype(z.dtype))
        zs.append(z)

    logits = z @ p.V.T + p.c
    loss, dlogits = softmax_cross_entropy(logits, y)
    cache = dict(x=x, zs=zs, masks=masks, dlogits=dlogits, K=K)
    return loss, cache


def backward(cache, p: DEQParams):
    """Ordinary backpropagation through all K applications."""
    x, zs, masks = cache["x"], cache["zs"], cache["masks"]
    dlogits, K = cache["dlogits"], cache["K"]

    z_out = zs[-1]
    dV = dlogits.T @ z_out
    dc = dlogits.sum(axis=0)
    u = dlogits @ p.V

    dW = np.zeros_like(p.W)
    dU = np.zeros_like(p.U)
    db = np.zeros_like(p.b)

    for k in range(K - 1, -1, -1):
        um = u * masks[k]
        dW += um.T @ zs[k]        # z_{k} is the input to step k+1
        dU += um.T @ x            # the injection enters at every step
        db += um.sum(axis=0)
        u = um @ p.W              # propagate to the previous step

    return DEQParams(dW, dU, db, dV, dc), K


def predict(x, p: DEQParams, K=20):
    inj = x @ p.U.T + p.b
    z = np.zeros((x.shape[0], p.W.shape[0]))
    for _ in range(K):
        z = np.maximum(z @ p.W.T + inj, 0.0)
    return (z @ p.V.T + p.c).argmax(axis=1)
