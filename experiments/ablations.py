"""Phase 3: seeds and solver ablations on the NumPy MNIST DEQ.

Two things Report II could not support:
  seeds      -- it used one seed, so differences between methods could not be
                separated from noise. Three seeds give a mean and a spread.
  ablations  -- how much does the forward solve actually need to converge,
                and how much Anderson memory is worth paying for?

    python experiments/ablations.py --what seeds
    python experiments/ablations.py --what tolerance
    python experiments/ablations.py --what memory
"""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from deq import unrolled                                         # noqa: E402
from deq.mlp_deq import backward, forward, init_params, predict   # noqa: E402
from deq.optim import Adam                                        # noqa: E402
from scripts.get_mnist import load                                # noqa: E402

SEED_METHODS = {
    "unrolled_K20":  ("unrolled", dict(K=20)),
    "exact":         ("deq", dict(mode="exact")),
    "neumann_k3":    ("deq", dict(mode="neumann", neumann_k=3)),
    "jacobian_free": ("deq", dict(mode="jacobian_free")),
}


def data():
    d = load()
    return (d["train_x"].astype(np.float64) / 255.0, d["train_y"].astype(np.int64),
            d["test_x"].astype(np.float64) / 255.0, d["test_y"].astype(np.int64))


def run(kind, kw, solver_kw, xtr, ytr, xte, yte, epochs=5, seed=0, batch=128):
    p = init_params(784, 128, 10, seed=seed)
    opt = Adam(p, lr=1e-3)
    rng = np.random.default_rng(seed)
    t_tot, fwd_iters = 0.0, []
    for _ in range(epochs):
        order = rng.permutation(len(xtr)); t0 = time.time()
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            if kind == "unrolled":
                _, cache = unrolled.forward(xtr[idx], ytr[idx], p, **kw)
                g, _ = unrolled.backward(cache, p)
            else:
                _, cache = forward(xtr[idx], ytr[idx], p, **solver_kw)
                g, _ = backward(cache, p, **kw, **solver_kw)
                fwd_iters.append(cache["solver_result"].n_iter)
            opt.step(g)
        t_tot += time.time() - t0
    if kind == "unrolled":
        acc = float((unrolled.predict(xte, p, **kw) == yte).mean())
    else:
        ok = 0
        for i in range(0, len(xte), 1000):
            pred, _ = predict(xte[i : i + 1000], p, **solver_kw)
            ok += int((pred == yte[i : i + 1000]).sum())
        acc = ok / len(xte)
    return dict(acc=acc, secs=t_tot / epochs,
                mean_fwd_iters=float(np.mean(fwd_iters)) if fwd_iters else float(kw.get("K", 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["seeds", "tolerance", "memory"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args()
    xtr, ytr, xte, yte = data()
    base = dict(solver="anderson", tol=1e-3, max_iter=50)
    out = {}

    if a.what == "seeds":
        for label, (kind, kw) in SEED_METHODS.items():
            accs = []
            for seed in (0, 1, 2):
                r = run(kind, kw, base, xtr, ytr, xte, yte, a.epochs, seed)
                accs.append(r["acc"]); print(f"  {label:<14} seed {seed}: {100*r['acc']:.2f}%")
            out[label] = dict(accs=accs, mean=float(np.mean(accs)), std=float(np.std(accs)))
            print(f"  {label:<14} -> {100*np.mean(accs):.2f} +/- {100*np.std(accs):.2f}")

    elif a.what == "tolerance":
        for tol in (1e-2, 1e-3, 1e-4):
            kwargs = dict(base, tol=tol)
            r = run("deq", dict(mode="exact"), kwargs, xtr, ytr, xte, yte, a.epochs)
            out[f"tol_{tol:g}"] = r
            print(f"  tol {tol:g}: acc {100*r['acc']:.2f}%  "
                  f"fwd {r['mean_fwd_iters']:.1f} iters  {r['secs']:.1f}s/epoch")

    else:  # memory
        for m in (2, 5, 10):
            kwargs = dict(base, m=m)
            r = run("deq", dict(mode="exact"), kwargs, xtr, ytr, xte, yte, a.epochs)
            out[f"m_{m}"] = r
            print(f"  Anderson m={m:<3} acc {100*r['acc']:.2f}%  "
                  f"fwd {r['mean_fwd_iters']:.1f} iters  {r['secs']:.1f}s/epoch")

    path = ROOT / "results" / f"ablation_{a.what}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"written to {path}")


if __name__ == "__main__":
    main()
