"""Convolutional DEQ in PyTorch with a hand-written implicit backward pass.

Autograd is used here for exactly one thing: the vector-Jacobian product of a
SINGLE evaluation of the layer. The fixed-point solve, the linear solve that
applies (I - J)^{-1}, and the assembly of the parameter gradients are written
out below. Autograd never sees the solver's trajectory, which is the whole
point: memory does not grow with the number of solver iterations.

The three backward modes match the NumPy implementation in deq/mlp_deq.py:
  exact          solve u = uJ + g to tolerance
  neumann        u = sum_{i=0..k} g J^i
  jacobian_free  u = g
"""

from __future__ import annotations

import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# solvers (tensor versions of deq/solvers.py)
# --------------------------------------------------------------------------

def fixed_point_solve(f, z0, max_iter=30, tol=1e-3, **_):
    z = z0
    for k in range(max_iter):
        zn = f(z)
        res = ((zn - z).norm() / (zn.norm() + 1e-8)).item()
        z = zn
        if res < tol:
            return z, k + 1, res
    return z, max_iter, res


def anderson_solve(f, z0, m=5, lam=1e-4, max_iter=30, tol=1e-3, beta=1.0):
    """Anderson acceleration with the problem-scaled Tikhonov term that
    Progress Report I found to be necessary (a fixed absolute lambda stalls
    once the residuals become small)."""
    bsz = z0.shape[0]
    flat = lambda t: t.reshape(bsz, -1)
    d = flat(z0).shape[1]

    X = torch.zeros(bsz, m, d, dtype=z0.dtype)
    F = torch.zeros(bsz, m, d, dtype=z0.dtype)
    X[:, 0], F[:, 0] = flat(z0), flat(f(z0))
    X[:, 1], F[:, 1] = F[:, 0], flat(f(F[:, 0].view_as(z0)))

    H = torch.zeros(bsz, m + 1, m + 1, dtype=z0.dtype)
    H[:, 0, 1:] = H[:, 1:, 0] = 1
    y = torch.zeros(bsz, m + 1, 1, dtype=z0.dtype)
    y[:, 0] = 1

    res = 1.0
    for k in range(2, max_iter):
        n = min(k, m)
        G = F[:, :n] - X[:, :n]
        GGt = G @ G.transpose(1, 2)
        scale = torch.diagonal(GGt, dim1=1, dim2=2).sum(1)[:, None, None] / n + 1e-30
        H[:, 1 : n + 1, 1 : n + 1] = GGt + lam * scale * torch.eye(n, dtype=z0.dtype)[None]
        alpha = torch.linalg.solve(H[:, : n + 1, : n + 1], y[:, : n + 1])[:, 1 : n + 1, 0]

        idx = k % m
        X[:, idx] = beta * (alpha[:, None] @ F[:, :n])[:, 0] + (1 - beta) * (
            alpha[:, None] @ X[:, :n])[:, 0]
        F[:, idx] = flat(f(X[:, idx].view_as(z0)))
        res = ((F[:, idx] - X[:, idx]).norm() / (F[:, idx].norm() + 1e-8)).item()
        if res < tol:
            return X[:, idx].view_as(z0), k + 1, res
    return X[:, k % m].view_as(z0), max_iter, res


SOLVERS = {"anderson": anderson_solve, "fixed_point": fixed_point_solve}


# --------------------------------------------------------------------------
# the equilibrium layer
# --------------------------------------------------------------------------

class ConvEqLayer(nn.Module):
    """f(z, x) = norm(z + norm(conv2(relu(conv1(z))) + x)), the standard
    residual form used for convolutional DEQs. The input x is injected at
    every evaluation rather than only at the start."""

    def __init__(self, channels=48, groups=8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.norm3 = nn.GroupNorm(groups, channels)
        # spectral-norm-style damping so the map starts as a contraction
        for c in (self.conv1, self.conv2):
            c.weight.data *= 0.5

    def forward(self, z, x):
        y = self.norm1(torch.relu(self.conv1(z)))
        return self.norm3(z + self.norm2(self.conv2(y) + x))


# --------------------------------------------------------------------------
# the implicit gradient, written by hand
# --------------------------------------------------------------------------

class _DEQRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer, cfg, *params):
        with torch.no_grad():
            z, n_fwd, res = SOLVERS[cfg["solver"]](
                lambda z: layer(z, x), torch.zeros_like(x),
                max_iter=cfg["max_iter"], tol=cfg["tol"], **cfg.get("solver_kw", {}))
        ctx.save_for_backward(z, x)
        ctx.layer, ctx.cfg = layer, cfg
        ctx.stats = dict(n_fwd=n_fwd, res=res)
        return z

    @staticmethod
    def backward(ctx, grad):
        z, x = ctx.saved_tensors
        layer, cfg = ctx.layer, ctx.cfg
        params = [p for p in layer.parameters() if p.requires_grad]

        # One layer evaluation, differentiable. Every Jacobian-vector product
        # below reuses this single graph; the solver is never differentiated.
        with torch.enable_grad():
            z0 = z.detach().requires_grad_(True)
            x0 = x.detach().requires_grad_(True)
            fz = layer(z0, x0)

        def vjp_z(u):
            return torch.autograd.grad(fz, z0, u, retain_graph=True)[0]

        mode = cfg["mode"]
        if mode == "exact":
            u, n_bwd, _ = SOLVERS[cfg["solver"]](
                lambda u: vjp_z(u) + grad, torch.zeros_like(grad),
                max_iter=cfg["max_iter"], tol=cfg["tol"])
        elif mode == "neumann":
            u = term = grad
            for _ in range(cfg["neumann_k"]):
                term = vjp_z(term)
                u = u + term
            n_bwd = cfg["neumann_k"]
        elif mode == "jacobian_free":
            u, n_bwd = grad, 0
        else:
            raise ValueError(mode)

        ctx.stats["n_bwd"] = n_bwd
        # One final VJP gives the parameter gradients and the gradient passed
        # back to the stem; dL/dtheta = u * df/dtheta from the implicit formula.
        grads = torch.autograd.grad(fz, [x0] + params, u, retain_graph=False)
        return (grads[0], None, None, *grads[1:])


class ConvDEQ(nn.Module):
    """Input stem -> equilibrium layer -> classifier head."""

    def __init__(self, channels=48, n_classes=10, mode="exact", neumann_k=3,
                 solver="anderson", tol=1e-3, max_iter=30):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, channels))
        self.layer = ConvEqLayer(channels)
        self.head = nn.Sequential(nn.GroupNorm(8, channels), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                  nn.Linear(channels * 16, n_classes))
        self.cfg = dict(mode=mode, neumann_k=neumann_k, solver=solver,
                        tol=tol, max_iter=max_iter)
        self.last_stats = {}

    def forward(self, img):
        x = self.stem(img)
        params = [p for p in self.layer.parameters() if p.requires_grad]
        z = _DEQRoot.apply(x, self.layer, self.cfg, *params)
        return self.head(z)


class UnrolledConv(nn.Module):
    """The same layer applied K times, differentiated by ordinary autograd
    through every step. This is the memory baseline."""

    def __init__(self, channels=48, n_classes=10, K=12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, channels))
        self.layer = ConvEqLayer(channels)
        self.head = nn.Sequential(nn.GroupNorm(8, channels), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                  nn.Linear(channels * 16, n_classes))
        self.K = K
        self.last_stats = {"n_fwd": K, "n_bwd": K}

    def forward(self, img):
        x = self.stem(img)
        z = torch.zeros_like(x)
        for _ in range(self.K):
            z = self.layer(z, x)
        return self.head(z)
