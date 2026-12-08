"""Verify the hand-written implicit backward pass against ordinary autograd.

For a contractive layer the unrolled network converges to the same fixed
point, so backpropagating through many unrolled steps must give the same
parameter gradients as the implicit formula. Deep unrolling is the ground
truth here: it uses nothing but standard autograd.

    python experiments/verify_torch_deq.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from deq.torch_deq import ConvDEQ, UnrolledConv  # noqa: E402

torch.set_num_threads(2)


def grads_of(model, img, y):
    model.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(img), y)
    loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def cosine(a, b):
    fa = torch.cat([a[k].flatten() for k in sorted(a)])
    fb = torch.cat([b[k].flatten() for k in sorted(b)])
    return (fa @ fb / (fa.norm() * fb.norm())).item(), (fa - fb).abs().max().item()


def main():
    torch.manual_seed(0)
    img = torch.randn(4, 3, 16, 16, dtype=torch.float64)
    y = torch.randint(0, 10, (4,))

    deq = ConvDEQ(channels=16, mode="exact", tol=1e-9, max_iter=200).double()
    ref = UnrolledConv(channels=16, K=60).double()
    ref.load_state_dict(copy.deepcopy(deq.state_dict()), strict=False)
    ref.stem.load_state_dict(deq.stem.state_dict())
    ref.layer.load_state_dict(deq.layer.state_dict())
    ref.head.load_state_dict(deq.head.state_dict())

    g_ref = grads_of(ref, img, y)
    print(f"{'backward mode':<18}{'cosine vs autograd':>20}{'max abs diff':>16}")
    for mode, kw in [("exact", {}), ("neumann", dict(neumann_k=5)),
                     ("neumann", dict(neumann_k=1)), ("jacobian_free", {})]:
        deq.cfg.update(mode=mode, **kw)
        c, d = cosine(grads_of(deq, img, y), g_ref)
        label = f"{mode}" + (f" k={kw['neumann_k']}" if kw else "")
        print(f"{label:<18}{c:>20.6f}{d:>16.3e}")

    deq.cfg.update(mode="exact")
    c, _ = cosine(grads_of(deq, img, y), g_ref)
    ok = c > 0.9999
    print(f"\nexact implicit gradient vs deep unrolling: {'PASS' if ok else 'FAIL'} "
          f"(cosine {c:.6f})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
