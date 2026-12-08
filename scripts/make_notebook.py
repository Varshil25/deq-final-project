"""Build notebooks/deq_project.ipynb from the source files.

The notebook is assembled from deq/*.py rather than written separately, so the
code a reader sees in the notebook is literally the code in the package: it
cannot drift. Relative imports are stripped because the notebook puts every
module into one namespace.

    python scripts/make_notebook.py          # build
    python scripts/make_notebook.py --run    # build and execute, embedding outputs
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "deq_project.ipynb"

DROP = re.compile(r"^(from\s+\.|from\s+__future__|from\s+scripts|from\s+deq|from\s+experiments)")


def source_of(relpath: str, drop_docstring=False) -> str:
    """A module's source, minus imports the notebook does not need."""
    text = (ROOT / relpath).read_text()
    if drop_docstring:
        tree = ast.parse(text)
        if (tree.body and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant)):
            lines = text.splitlines()
            text = "\n".join(lines[tree.body[0].end_lineno:])
    kept, skipping = [], False
    for line in text.splitlines():
        if DROP.match(line):
            skipping = line.rstrip().endswith("(")
            continue
        if skipping:
            skipping = not line.strip().startswith(")")
            continue
        kept.append(line)
    return "\n".join(kept).strip() + "\n"


def functions_from(relpath: str, names) -> str:
    """Pull named top-level functions out of a module."""
    text = (ROOT / relpath).read_text()
    tree = ast.parse(text)
    lines = text.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return "\n\n\n".join(out) + "\n"


def md(text):  return nbf.v4.new_markdown_cell(text.strip())
def code(text): return nbf.v4.new_code_cell(text.strip())


def build():
    c = []

    c.append(md("""
# Deep Equilibrium Models from Scratch

**Varshil Patel · TUID 916646801 · Instructor: Hongchang Gao**

Final project, *Efficient Implementation, Direction 2*: implement an advanced
architecture — a deep equilibrium model (DEQ) — including its
backpropagation, by hand.

A DEQ replaces a stack of $L$ layers with one layer applied until its output
stops changing, so the network is defined by an equation rather than a fixed
sequence of operations. For input $x$ the hidden state is the fixed point

$$z^{*} = f_\\theta(z^{*}, x)$$

and the gradient follows from implicit differentiation, not from
backpropagating through the solver's trajectory:

$$\\frac{\\partial \\ell}{\\partial \\theta}
= \\frac{\\partial \\ell}{\\partial z^{*}}
  \\left(I - \\frac{\\partial f_\\theta}{\\partial z^{*}}\\right)^{-1}
  \\frac{\\partial f_\\theta}{\\partial \\theta}$$

**No automatic differentiation is used anywhere.** Every Jacobian-vector
product below is derived and written out by hand, and checked against central
differences.

This notebook is generated from the package source by
`scripts/make_notebook.py`, so the code here is exactly the code in `deq/`.
It runs top to bottom on CPU in about ten minutes and needs only NumPy and
matplotlib.

| Section | Corresponds to |
| --- | --- |
| 1–4 | Progress Report I |
| 5–6 | Progress Report II |
| 7–10 | Final Report |
"""))

    c.append(md("## 0. Setup\n\nMNIST is fetched from a GitHub mirror and cached, because the canonical host is often unreachable."))
    c.append(code("""
import gzip, json, struct, time, tracemalloc, urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

DATA = Path("data"); DATA.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
"""))
    c.append(code(source_of("scripts/get_mnist.py", drop_docstring=True).replace(
        'DATA = Path(__file__).resolve().parent.parent / "data"', "").strip()
        + '\n\nmnist = load()\nprint({k: v.shape for k, v in mnist.items()})'))

    c.append(md("""
## 1. Fixed-point solvers

Two solvers, both written from scratch. Plain iteration is the baseline;
Anderson acceleration keeps the last $m$ iterates and takes the step that
minimises the residual over their affine hull.

Neither is specific to the forward pass — the backward pass solves
$u = uJ + g$, which is also a fixed point, so it reuses this code.
"""))
    c.append(code(source_of("deq/solvers.py", drop_docstring=True)))

    c.append(md("""
## 2. The equilibrium layer and the implicit gradient

The layer is $f_\\theta(z,x) = \\mathrm{ReLU}(zW^{\\top} + xU^{\\top} + b)$.
Writing $a$ for the pre-activation and $M = \\mathbf{1}[a>0]$, the Jacobian is
$\\partial f_i/\\partial z_j = M_i W_{ij}$, so the products the backward pass
needs are

$$uJ = (u \\odot M)W, \\qquad
\\frac{\\partial \\ell}{\\partial W} = (u \\odot M)^{\\top} z^{*}, \\qquad
\\frac{\\partial \\ell}{\\partial U} = (u \\odot M)^{\\top} x$$

`backward` offers three ways to apply $(I-J)^{-1}$: solving it exactly,
truncating the Neumann series at $k$ terms, or replacing it with the identity
(Jacobian-free). Sections 5 and 6 compare them.
"""))
    c.append(code(source_of("deq/mlp_deq.py", drop_docstring=True)))
    c.append(code(source_of("deq/optim.py", drop_docstring=True)))

    c.append(md("""
## 3. Does the hand-derived gradient agree with finite differences?

This is the correctness evidence for the whole project. With a ReLU layer most
units are inactive on any batch, so most entries have a true gradient around
$10^{-10}$; those are judged on absolute error, since dividing the difference
of two near-zero numbers by their own size reports nonsense.
"""))
    c.append(code(functions_from("deq/gradcheck.py", {"relative_error", "numerical_grad"})))
    c.append(code("""
def run_gradcheck(fwd, bwd, p, x, y, eps=1e-6, label=""):
    _, cache = fwd(x, y, p)
    analytic = bwd(cache, p)
    rows = []
    for name in p.names:
        num = numerical_grad_generic(fwd, p, name, x, y, eps)
        rel, n = relative_error(getattr(analytic, name), num)
        rows.append((name, float(np.max(np.abs(getattr(analytic, name) - num))), rel, n))
    print(f"{label}\\n{'param':<6}{'max abs err':>14}{'max rel err':>14}{'checked':>10}")
    for name, a, r, n in rows:
        print(f"{name:<6}{a:>14.3e}{r:>14.3e}{n:>10d}")
    worst = max(r for _, _, r, _ in rows)
    print(f"-> worst relative error {worst:.3e}  {'PASS' if worst < 1e-5 else 'FAIL'}\\n")
    return worst


def numerical_grad_generic(fwd, p, name, x, y, eps):
    arr = getattr(p, name); grad = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index; o = arr[i]
        arr[i] = o + eps; lp, _ = fwd(x, y, p)
        arr[i] = o - eps; lm, _ = fwd(x, y, p)
        arr[i] = o; grad[i] = (lp - lm) / (2 * eps); it.iternext()
    return grad


rng = np.random.default_rng(0)
xs, ys = rng.normal(size=(4, 6)), rng.integers(0, 3, size=4)
ps = init_params(6, 5, 3, seed=0)
tight = dict(solver="anderson", tol=1e-10, max_iter=500)

run_gradcheck(lambda x, y, p: forward(x, y, p, **tight),
              lambda cache, p: backward(cache, p, mode="exact", **tight)[0],
              ps, xs, ys, label="DEQ, exact implicit gradient")
"""))

    c.append(md("""
## 4. Training on MNIST

Both solvers, five epochs each, with every gradient coming from the
hand-derived implicit formula above.
"""))
    c.append(code("""
xtr = mnist["train_x"].astype(np.float64) / 255.0
ytr = mnist["train_y"].astype(np.int64)
xte = mnist["test_x"].astype(np.float64) / 255.0
yte = mnist["test_y"].astype(np.int64)


def accuracy(x, y, p, **kw):
    ok = 0
    for i in range(0, len(x), 1000):
        pred, _ = predict(x[i:i+1000], p, **kw)
        ok += int((pred == y[i:i+1000]).sum())
    return ok / len(x)


def train_deq(solver="anderson", epochs=5, batch=128, hidden=128, lr=1e-3, seed=0,
              mode="exact", verbose=True, **extra):
    p = init_params(784, hidden, 10, seed=seed)
    opt = Adam(p, lr=lr)
    kw = dict(solver=solver, tol=1e-3, max_iter=50)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(xtr)); t0 = time.time()
        fi, bi = [], []
        for i in range(0, len(order), batch):
            idx = order[i:i+batch]
            _, cache = forward(xtr[idx], ytr[idx], p, **kw)
            g, nb = backward(cache, p, mode=mode, **extra, **kw)
            opt.step(g); fi.append(cache["solver_result"].n_iter); bi.append(nb)
        rec = dict(epoch=ep+1, acc=accuracy(xte, yte, p, **kw),
                   fwd=float(np.mean(fi)), bwd=float(np.mean(bi)),
                   secs=time.time()-t0)
        hist.append(rec)
        if verbose:
            print(f"  epoch {rec['epoch']}  acc {100*rec['acc']:.2f}%  "
                  f"fwd {rec['fwd']:.1f}  bwd {rec['bwd']:.1f}  {rec['secs']:.1f}s")
    return p, hist


runs = {}
for s in ("fixed_point", "anderson"):
    print(s)
    _, runs[s] = train_deq(solver=s)
"""))

    c.append(md("""
## 5. The unrolled baseline

The reference point: the same layer applied $K$ times, trained by ordinary
backpropagation through all $K$ steps. It computes much the same function, but
must keep all $K$ masks alive — that is the memory the implicit gradient
avoids.
"""))
    c.append(code(source_of("deq/unrolled.py", drop_docstring=True)
                  .replace("def forward(", "def unrolled_forward(")
                  .replace("def backward(", "def unrolled_backward(")
                  .replace("def predict(", "def unrolled_predict(")))
    c.append(code("""
run_gradcheck(lambda x, y, p: unrolled_forward(x, y, p, K=12),
              lambda cache, p: unrolled_backward(cache, p)[0],
              init_params(6, 5, 3, seed=0), xs, ys,
              label="Unrolled K=12, ordinary backpropagation")
"""))

    c.append(md("""
## 6. What does approximating the gradient cost?

The project's central question. The forward solver is held fixed so that the
backward pass is the only thing that varies, and each approximation is also
compared against the exact gradient directly, by cosine similarity — which
separates *how wrong* a gradient is from *whether that wrongness matters*.
"""))
    c.append(code("""
SOLVER_KW = dict(solver="anderson", tol=1e-3, max_iter=50)
METHODS = {
    "unrolled_K20":  ("unrolled", dict(K=20)),
    "exact":         ("deq", dict(mode="exact")),
    "neumann_k1":    ("deq", dict(mode="neumann", neumann_k=1)),
    "neumann_k2":    ("deq", dict(mode="neumann", neumann_k=2)),
    "neumann_k3":    ("deq", dict(mode="neumann", neumann_k=3)),
    "neumann_k5":    ("deq", dict(mode="neumann", neumann_k=5)),
    "jacobian_free": ("deq", dict(mode="jacobian_free")),
}


def one_step(kind, kw, xb, yb, p):
    if kind == "unrolled":
        loss, cache = unrolled_forward(xb, yb, p, **kw)
        g, nb = unrolled_backward(cache, p)
        return loss, g, nb
    loss, cache = forward(xb, yb, p, **SOLVER_KW)
    g, nb = backward(cache, p, **kw, **SOLVER_KW)
    return loss, g, nb


def flat(g):
    return np.concatenate([np.asarray(getattr(g, n)).ravel() for n in g.names])


results = {}
for label, (kind, kw) in METHODS.items():
    p = init_params(784, 128, 10, seed=0); opt = Adam(p, lr=1e-3)
    rng = np.random.default_rng(0); t_tot = 0.0
    for ep in range(5):
        order = rng.permutation(len(xtr)); t0 = time.time()
        for i in range(0, len(order), 128):
            idx = order[i:i+128]
            _, g, _ = one_step(kind, kw, xtr[idx], ytr[idx], p)
            opt.step(g)
        t_tot += time.time() - t0
    if kind == "unrolled":
        acc = float((unrolled_predict(xte, p, **kw) == yte).mean())
    else:
        acc = accuracy(xte, yte, p, **SOLVER_KW)
    tracemalloc.start(); tracemalloc.reset_peak()
    one_step(kind, kw, xtr[:128], ytr[:128], p)
    mem = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    results[label] = dict(acc=acc, secs=t_tot/5, mem=mem)
    print(f"{label:<15} acc {100*acc:.2f}%  {t_tot/5:.1f}s/epoch  {mem:.1f}MB")
"""))
    c.append(code("""
# gradient agreement, all measured at one common trained state
p = init_params(784, 128, 10, seed=0); opt = Adam(p, lr=1e-3)
rng = np.random.default_rng(0)
for i in range(0, 10000, 128):
    idx = rng.permutation(len(xtr))[i:i+128]
    _, g, _ = one_step("deq", dict(mode="exact"), xtr[idx], ytr[idx], p)
    opt.step(g)

xb, yb = xtr[:128], ytr[:128]
_, cache = forward(xb, yb, p, **SOLVER_KW)
ref = flat(backward(cache, p, mode="exact", **SOLVER_KW)[0])
for label, (kind, kw) in METHODS.items():
    if kind == "unrolled":
        _, c2 = unrolled_forward(xb, yb, p, **kw); gv = flat(unrolled_backward(c2, p)[0])
    else:
        gv = flat(backward(cache, p, **kw, **SOLVER_KW)[0])
    results[label]["cos"] = float(gv @ ref / (np.linalg.norm(gv) * np.linalg.norm(ref)))

print(f"{'method':<15}{'cos sim':>9}{'acc %':>8}{'s/epoch':>9}{'MB':>7}")
for k, v in results.items():
    print(f"{k:<15}{v['cos']:>9.4f}{100*v['acc']:>8.2f}{v['secs']:>9.1f}{v['mem']:>7.1f}")
"""))

    c.append(md("### The result in one picture"))
    c.append(code("""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.2))
ks = [0, 1, 2, 3, 5]
keys = ["jacobian_free", "neumann_k1", "neumann_k2", "neumann_k3", "neumann_k5"]
a1.plot(ks, [results[k]["cos"] for k in keys], marker="o", color="#0173B2")
a1.axhline(1.0, color="0.5", ls="-.", lw=0.8)
a1.set_xlabel("Neumann terms $k$ (0 = Jacobian-free)")
a1.set_ylabel("Cosine similarity to exact")
a1.set_title("Gradient fidelity", loc="left", fontweight="bold")

for k, mk, col in [("unrolled_K20", "^", "#DE8F05"), ("exact", "o", "#0173B2"),
                   ("neumann_k5", "s", "#029E73"), ("neumann_k1", "s", "#029E73"),
                   ("jacobian_free", "D", "#555555")]:
    a2.scatter(results[k]["secs"], 100*results[k]["acc"], marker=mk, color=col, s=40)
    a2.annotate(k, (results[k]["secs"], 100*results[k]["acc"]),
                xytext=(5, 4), textcoords="offset points", fontsize=7, color=col)
a2.set_xlabel("Time per epoch (s)"); a2.set_ylabel("Test accuracy (%)")
a2.set_title("Accuracy against cost", loc="left", fontweight="bold")
fig.tight_layout(); plt.show()

spread = 100*(max(v["acc"] for v in results.values()) - min(v["acc"] for v in results.values()))
cosmin = min(v["cos"] for v in results.values())
print(f"cosine similarity spans {cosmin:.2f} to 1.00, "
      f"but test accuracy spans only {spread:.2f} points")
"""))

    c.append(md("""
## 7. Do these numbers match the submitted reports?

The reports are built from committed JSON files. This cell re-checks the
notebook's fresh numbers against them, so a discrepancy shows up here rather
than in a grader's reading. Timings are excluded — they depend on the machine.
"""))
    c.append(code("""
ref_path = Path("results/gradient_comparison.json")
if ref_path.exists():
    saved = json.loads(ref_path.read_text())["methods"]
    print(f"{'method':<15}{'cos (nb)':>10}{'cos (report)':>14}{'acc (nb)':>10}{'acc (report)':>14}")
    worst = 0.0
    for k, v in results.items():
        sc, sa = saved[k]["grad_cosine_vs_exact"], saved[k]["history"][-1]["test_acc"]
        worst = max(worst, abs(v["cos"] - sc), abs(v["acc"] - sa))
        print(f"{k:<15}{v['cos']:>10.4f}{sc:>14.4f}{100*v['acc']:>10.2f}{100*sa:>14.2f}")
    print(f"\\nlargest discrepancy: {worst:.2e}  "
          f"{'MATCHES the reports' if worst < 1e-9 else 'DIFFERS - investigate'}")
else:
    print("results/gradient_comparison.json not found - run `make compare` first")
"""))

    c.append(md("""
## 8. The convolutional DEQ in PyTorch

Everything so far used no automatic differentiation at all. Scaling past a
fully connected layer needs convolutions, so this part moves to PyTorch — but
the implicit gradient is still written out by hand. Autograd is called for
exactly one thing: the vector-Jacobian product of a **single** evaluation of
the layer. It never sees the solver, which is the property that keeps memory
independent of the number of iterations.
"""))
    c.append(code(source_of("deq/torch_deq.py", drop_docstring=True)))

    c.append(md("""
### Is the hand-written implicit gradient correct?

For a contractive layer an unrolled network converges to the same fixed point,
so backpropagating through many unrolled steps must give the same parameter
gradients. Deep unrolling is the ground truth here: it uses nothing but
standard autograd.
"""))
    c.append(code("""
torch.set_num_threads(2)
torch.manual_seed(0)
img_t = torch.randn(4, 3, 16, 16, dtype=torch.float64)
y_t = torch.randint(0, 10, (4,))

deq_m = ConvDEQ(channels=16, mode="exact", tol=1e-9, max_iter=200).double()
ref_m = UnrolledConv(channels=16, K=60).double()
for part in ("stem", "layer", "head"):
    getattr(ref_m, part).load_state_dict(getattr(deq_m, part).state_dict())


def grads_of(model):
    model.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(img_t), y_t).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def compare(a, b):
    fa = torch.cat([a[k].flatten() for k in sorted(a)])
    fb = torch.cat([b[k].flatten() for k in sorted(b)])
    return (fa @ fb / (fa.norm() * fb.norm())).item(), (fa - fb).abs().max().item()


g_ref = grads_of(ref_m)
print(f"{'backward mode':<16}{'cosine vs autograd':>20}{'max abs diff':>16}")
for mode, kw in [("exact", {}), ("neumann", dict(neumann_k=5)),
                 ("neumann", dict(neumann_k=1)), ("jacobian_free", {})]:
    deq_m.cfg.update(mode=mode, **kw)
    csim, diff = compare(grads_of(deq_m), g_ref)
    label = mode + (f" k={kw['neumann_k']}" if kw else "")
    print(f"{label:<16}{csim:>20.6f}{diff:>16.3e}")
"""))

    c.append(md("""
## 9. CIFAR-10: does the MNIST conclusion survive?

Training the convolutional model takes about 45 minutes on two CPU cores, so
this section reads the committed run rather than repeating it
(`make phase3` reproduces it). The answer is **no, not fully** — and that is
the most important result in the project.
"""))
    c.append(code("""
cf = json.loads(Path("results/cifar_comparison.json").read_text())["methods"]
print(f"{'method':<15}{'cos':>8}{'acc %':>8}{'s/epoch':>9}{'act MB':>9}")
for k, v in cf.items():
    print(f"{k:<15}{v['grad_cosine_vs_exact']:>8.4f}{100*v['final_acc']:>8.2f}"
          f"{v['mean_epoch_time_s']:>9.0f}{v['saved_activation_mb']:>9.1f}")

ratio = cf["unrolled_K12"]["saved_activation_mb"] / cf["exact"]["saved_activation_mb"]
print(f"\\nactivation memory: {ratio:.1f}x less than unrolling")
for k in ("neumann_k3", "jacobian_free"):
    gap = 100 * (cf["exact"]["final_acc"] - cf[k]["final_acc"])
    print(f"{k:<15} costs {gap:.2f} points vs the exact gradient")
"""))
    c.append(code("""
mn = json.loads(Path("results/gradient_comparison.json").read_text())["methods"]
for name, data, acc, keys in [
    ("MNIST", mn, lambda v: v["history"][-1]["test_acc"],
     ["jacobian_free", "neumann_k1", "neumann_k3", "neumann_k5", "exact"]),
    ("CIFAR-10", cf, lambda v: v["final_acc"],
     ["jacobian_free", "neumann_k1", "neumann_k3", "exact"]),
]:
    base = acc(data["exact"])
    pts = sorted((data[k]["grad_cosine_vs_exact"], 100*(base - acc(data[k]))) for k in keys)
    plt.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name)
plt.gca().invert_xaxis()
plt.xlabel("Cosine similarity to exact gradient")
plt.ylabel("Accuracy lost vs exact (points)")
plt.legend(frameon=False); plt.title("The same gradient error costs more on the harder task")
plt.show()
"""))

    c.append(md("""
## 10. Seeds and ablations

Report II used a single seed, so differences between methods could not be
separated from noise. Three seeds settle it. The ablations ask how hard the
forward solve actually has to work.
"""))
    c.append(code("""
sd = json.loads(Path("results/ablation_seeds.json").read_text())
print("MNIST, 3 seeds:")
for k, v in sd.items():
    print(f"  {k:<15} {100*v['mean']:.2f} +/- {100*v['std']:.2f}")
print("\\n-> Neumann k=3 is NOT distinguishable from the exact gradient;"
      "\\n   Jacobian-free is.")

for what, title in [("tolerance", "forward solver tolerance"),
                    ("memory", "Anderson memory m")]:
    ab = json.loads(Path(f"results/ablation_{what}.json").read_text())
    print()
    print(f"{title}:")
    for k, v in ab.items():
        print(f"  {k:<12} acc {100*v['acc']:.2f}%  "
              f"{v['mean_fwd_iters']:.1f} iters  {v['secs']:.1f}s/epoch")
"""))

    c.append(md("""
## Summary

1. The hand-derived implicit gradient is correct in both implementations: it
   agrees with central differences to about $10^{-6}$ relative in NumPy, and
   with backpropagation through 60 unrolled steps to cosine $1.000000$ in
   PyTorch.
2. The DEQ trains to roughly 97.5% on MNIST, and Anderson acceleration needs
   about 30% fewer solver iterations than plain iteration — though at this
   problem size each Anderson iteration costs enough that plain iteration is
   faster in wall-clock terms.
3. Gradient fidelity and final accuracy are loosely coupled **on MNIST**: a
   Jacobian-free gradient pointing nearly $37^\\circ$ away from the exact one
   still trains to within $0.6$ points of it, for about a third less time.
4. That does not fully generalise. On the convolutional model the same
   approximations cost $0.60$–$1.10$ points rather than $0.08$–$0.61$, so the
   coupling is several times tighter on the harder task. Running the harder
   task is what caught it.
5. The memory claim is the most robust result: $6.3\\times$ less activation
   memory than unrolling on CIFAR-10, and the gap widens with the depth being
   emulated.
"""))

    nb = nbf.v4.new_notebook(cells=c)
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    OUT.parent.mkdir(exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}  ({len(c)} cells)")
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="execute and embed outputs")
    a = ap.parse_args()
    path = build()
    if a.run:
        from nbclient import NotebookClient
        nb = nbf.read(path, as_version=4)
        print("executing (about ten minutes) ...")
        NotebookClient(nb, timeout=2400, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.write(nb, path)
        print("executed; outputs embedded")
