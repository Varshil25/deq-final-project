"""Phase 2: compare ways of computing the DEQ gradient, against an unrolled baseline.

The forward solver is held fixed (Anderson, m=5, tol 1e-3) so the only thing
that varies is how (I - J)^{-1} is applied in the backward pass.

    python experiments/compare_gradients.py --epochs 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deq import unrolled                                        # noqa: E402
from deq.mlp_deq import backward, forward, init_params, predict  # noqa: E402
from experiments.train_mnist_numpy import Adam                   # noqa: E402
from scripts.get_mnist import load                               # noqa: E402

SOLVER_KW = dict(solver="anderson", tol=1e-3, max_iter=50)

# label -> (kind, kwargs)
METHODS = {
    "unrolled_K20":   ("unrolled", dict(K=20)),
    "exact":          ("deq", dict(mode="exact")),
    "neumann_k1":     ("deq", dict(mode="neumann", neumann_k=1)),
    "neumann_k2":     ("deq", dict(mode="neumann", neumann_k=2)),
    "neumann_k3":     ("deq", dict(mode="neumann", neumann_k=3)),
    "neumann_k5":     ("deq", dict(mode="neumann", neumann_k=5)),
    "jacobian_free":  ("deq", dict(mode="jacobian_free")),
}


def step(kind, kw, xb, yb, p):
    """One forward+backward. Returns loss, grads, backward iteration count."""
    if kind == "unrolled":
        loss, cache = unrolled.forward(xb, yb, p, **kw)
        grads, n_bwd = unrolled.backward(cache, p)
        return loss, grads, n_bwd, kw["K"]
    loss, cache = forward(xb, yb, p, **SOLVER_KW)
    grads, n_bwd = backward(cache, p, **kw, **SOLVER_KW)
    return loss, grads, n_bwd, cache["solver_result"].n_iter


def peak_memory(kind, kw, xb, yb, p):
    """Peak Python-heap allocation for a single forward+backward, in MB."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    step(kind, kw, xb, yb, p)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def flat(g):
    return np.concatenate([np.asarray(getattr(g, n)).ravel() for n in g.names])


def cosine_vs_exact(xb, yb, p):
    """Cosine similarity of each approximate gradient against the exact one,
    measured at the same parameters on the same batch."""
    _, cache = forward(xb, yb, p, **SOLVER_KW)
    ref = flat(backward(cache, p, mode="exact", **SOLVER_KW)[0])
    out = {}
    for label, (kind, kw) in METHODS.items():
        if kind == "unrolled":
            _, c2 = unrolled.forward(xb, yb, p, **kw)
            g = flat(unrolled.backward(c2, p)[0])
        else:
            g = flat(backward(cache, p, **kw, **SOLVER_KW)[0])
        out[label] = float(g @ ref / (np.linalg.norm(g) * np.linalg.norm(ref) + 1e-30))
    return out


def evaluate(x, y, p, kind, kw, batch=1000):
    correct = 0
    for i in range(0, len(x), batch):
        if kind == "unrolled":
            pred = unrolled.predict(x[i : i + batch], p, **kw)
        else:
            pred, _ = predict(x[i : i + batch], p, **SOLVER_KW)
        correct += int((pred == y[i : i + batch]).sum())
    return correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="",
                    help="suffix for the results filename; use it when trying "
                         "settings, so the committed run the report cites "
                         "is not overwritten")
    args = ap.parse_args()

    d = load()
    xtr = d["train_x"].astype(np.float64) / 255.0
    ytr = d["train_y"].astype(np.int64)
    xte = d["test_x"].astype(np.float64) / 255.0
    yte = d["test_y"].astype(np.int64)

    results = {}
    for label, (kind, kw) in METHODS.items():
        p = init_params(784, args.hidden, 10, seed=args.seed)
        opt = Adam(p, lr=args.lr)
        rng = np.random.default_rng(args.seed)
        history, t_total = [], 0.0

        for epoch in range(args.epochs):
            order = rng.permutation(len(xtr))
            t0 = time.time()
            losses, bwd_iters, fwd_iters = [], [], []
            for i in range(0, len(order), args.batch):
                idx = order[i : i + args.batch]
                loss, grads, n_bwd, n_fwd = step(kind, kw, xtr[idx], ytr[idx], p)
                opt.step(grads)
                losses.append(loss); bwd_iters.append(n_bwd); fwd_iters.append(n_fwd)
            dt = time.time() - t0
            t_total += dt
            history.append(dict(
                epoch=epoch + 1, train_loss=float(np.mean(losses)),
                test_acc=evaluate(xte, yte, p, kind, kw),
                mean_fwd_iters=float(np.mean(fwd_iters)),
                mean_bwd_iters=float(np.mean(bwd_iters)),
                epoch_time_s=dt,
            ))

        mem = peak_memory(kind, kw, xtr[: args.batch], ytr[: args.batch], p)
        results[label] = dict(history=history, peak_mem_mb=mem,
                              mean_epoch_time_s=t_total / args.epochs)
        h = history[-1]
        print(f"{label:<15} acc {100*h['test_acc']:.2f}%  "
              f"fwd {h['mean_fwd_iters']:.1f}  bwd {h['mean_bwd_iters']:.1f}  "
              f"{results[label]['mean_epoch_time_s']:.1f}s/ep  {mem:.1f}MB")

    # gradient agreement, measured at a common trained state
    p = init_params(784, args.hidden, 10, seed=args.seed)
    opt = Adam(p, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    for i in range(0, 10000, args.batch):
        idx = rng.permutation(len(xtr))[i : i + args.batch]
        _, g, _, _ = step("deq", dict(mode="exact"), xtr[idx], ytr[idx], p)
        opt.step(g)
    cos = cosine_vs_exact(xtr[: args.batch], ytr[: args.batch], p)
    print("\ncosine similarity vs exact gradient:")
    for k, v in cos.items():
        print(f"  {k:<15} {v:.4f}")
    for k in results:
        results[k]["grad_cosine_vs_exact"] = cos[k]

    out = ROOT / "results" / f"gradient_comparison{args.tag}.json"
    out.write_text(json.dumps(dict(config=vars(args), methods=results), indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
