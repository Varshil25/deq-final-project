"""Phase 3: the four-method comparison on a convolutional DEQ, CIFAR-10.

Same controlled design as the MNIST study: one architecture, one forward
solver, only the backward pass varies. Activation memory is measured exactly,
by summing the bytes of every tensor autograd saves for backward -- which is
the quantity the DEQ is supposed to hold constant in the effective depth.

    python experiments/train_cifar.py --epochs 3 --train-size 10000
"""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from deq.torch_deq import ConvDEQ, UnrolledConv   # noqa: E402
from scripts.get_cifar import load                # noqa: E402

torch.set_num_threads(2)

METHODS = {
    "unrolled_K12":  dict(kind="unrolled", K=12),
    "exact":         dict(kind="deq", mode="exact"),
    "neumann_k1":    dict(kind="deq", mode="neumann", neumann_k=1),
    "neumann_k3":    dict(kind="deq", mode="neumann", neumann_k=3),
    "jacobian_free": dict(kind="deq", mode="jacobian_free"),
}

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def build(spec, channels):
    if spec["kind"] == "unrolled":
        return UnrolledConv(channels=channels, K=spec["K"])
    return ConvDEQ(channels=channels,
                   mode=spec["mode"], neumann_k=spec.get("neumann_k", 3))


class SavedBytes:
    """Sum the bytes of every tensor autograd stores for the backward pass."""

    def __enter__(self):
        self.total = 0
        def pack(t):
            self.total += t.numel() * t.element_size()
            return t
        self.hook = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)
        self.hook.__enter__()
        return self

    def __exit__(self, *a):
        self.hook.__exit__(*a)


def flat_grad(model):
    return torch.cat([p.grad.flatten() for _, p in sorted(model.named_parameters())
                      if p.grad is not None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train-size", type=int, default=10000)
    ap.add_argument("--test-size", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    d = load()
    def prep(x):
        t = torch.from_numpy(x).float().permute(0, 3, 1, 2) / 255.0
        return (t - MEAN) / STD
    xtr = prep(d["train_x"][: a.train_size]); ytr = torch.from_numpy(d["train_y"][: a.train_size])
    xte = prep(d["test_x"][: a.test_size]);   yte = torch.from_numpy(d["test_y"][: a.test_size])
    print(f"train {tuple(xtr.shape)}  test {tuple(xte.shape)}")

    results = {}
    for label, spec in METHODS.items():
        torch.manual_seed(a.seed)
        model = build(spec, a.channels)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        g = torch.Generator().manual_seed(a.seed)
        hist, t_tot = [], 0.0

        for ep in range(a.epochs):
            model.train(); order = torch.randperm(len(xtr), generator=g); t0 = time.time()
            losses = []
            for i in range(0, len(order), a.batch):
                idx = order[i : i + a.batch]
                opt.zero_grad(set_to_none=True)
                loss = Fn.cross_entropy(model(xtr[idx]), ytr[idx])
                loss.backward(); opt.step(); losses.append(loss.item())
            dt = time.time() - t0; t_tot += dt

            model.eval(); correct = 0
            with torch.no_grad():
                for i in range(0, len(xte), 250):
                    correct += (model(xte[i : i + 250]).argmax(1) == yte[i : i + 250]).sum().item()
            acc = correct / len(xte)
            hist.append(dict(epoch=ep + 1, train_loss=float(np.mean(losses)),
                             test_acc=acc, epoch_time_s=dt))
            print(f"  {label:<14} epoch {ep+1}  loss {np.mean(losses):.3f}  "
                  f"acc {100*acc:.2f}%  {dt:.0f}s")

        # activation memory for one forward+backward
        opt.zero_grad(set_to_none=True)
        with SavedBytes() as sb:
            Fn.cross_entropy(model(xtr[: a.batch]), ytr[: a.batch]).backward()
        results[label] = dict(history=hist, mean_epoch_time_s=t_tot / a.epochs,
                              saved_activation_mb=sb.total / 1e6,
                              final_acc=hist[-1]["test_acc"])
        # checkpoint after each method: a long run that is interrupted keeps
        # everything finished so far instead of losing all of it
        partial = ROOT / "results" / f"cifar_comparison{a.tag}.json"
        partial.write_text(json.dumps(dict(config=vars(a), methods=results), indent=2))
        print(f"  {label:<14} {t_tot/a.epochs:.0f}s/epoch  "
              f"{sb.total/1e6:.1f}MB activations  acc {100*hist[-1]['test_acc']:.2f}%")

    # gradient agreement at one common state
    torch.manual_seed(a.seed)
    ref_model = ConvDEQ(channels=a.channels, mode="exact")
    opt = torch.optim.Adam(ref_model.parameters(), lr=a.lr)
    g = torch.Generator().manual_seed(a.seed)
    # a short warm-up so the gradients are compared at a trained state, not at
    # initialisation; capped by the data actually available
    steps = max(1, min(20, len(xtr) // a.batch))
    order = torch.randperm(len(xtr), generator=g)
    for s_i in range(steps):
        idx = order[s_i * a.batch : (s_i + 1) * a.batch]
        opt.zero_grad(set_to_none=True)
        Fn.cross_entropy(ref_model(xtr[idx]), ytr[idx]).backward(); opt.step()

    xb, yb = xtr[: a.batch], ytr[: a.batch]
    ref_model.cfg.update(mode="exact")
    ref_model.zero_grad(set_to_none=True)
    Fn.cross_entropy(ref_model(xb), yb).backward()
    ref = flat_grad(ref_model)
    print("\ncosine similarity vs exact gradient:")
    for label, spec in METHODS.items():
        if spec["kind"] == "unrolled":
            m = UnrolledConv(channels=a.channels, K=spec["K"])
            m.stem.load_state_dict(ref_model.stem.state_dict())
            m.layer.load_state_dict(ref_model.layer.state_dict())
            m.head.load_state_dict(ref_model.head.state_dict())
        else:
            m = ref_model
            m.cfg.update(mode=spec["mode"], neumann_k=spec.get("neumann_k", 3))
        m.zero_grad(set_to_none=True)
        Fn.cross_entropy(m(xb), yb).backward()
        gv = flat_grad(m)
        cos = float(gv @ ref / (gv.norm() * ref.norm()))
        results[label]["grad_cosine_vs_exact"] = cos
        print(f"  {label:<14} {cos:.4f}")

    out = ROOT / "results" / f"cifar_comparison{a.tag}.json"
    out.write_text(json.dumps(dict(config=vars(a), methods=results), indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
