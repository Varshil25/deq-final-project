# End-to-end plan

Project: implementing deep equilibrium models (DEQ) from scratch — Efficient
Implementation track, Direction 2.

Three submissions, three phases. Each phase ends with a report built from the
shared LaTeX template in `reports/`, so every submission looks identical.

| Deadline | Submission | Points | Phase |
| --- | --- | --- | --- |
| Nov 17, 11:59pm | Progress Report I | 15 | Phase 1 — NumPy DEQ, MNIST (submitted) |
| Dec 1, 11:59pm | Progress Report II | 15 | Phase 2 — gradient comparison, MNIST (submitted) |
| Dec 8, 11:59pm | Final Report + source code | 50 | Phase 3 — conv port, ablations, write-up |

**Note:** the source code is submitted alongside the final report, so the
repository is a graded artifact in its own right, not just a working area.

---

## Phase 1 — NumPy DEQ (Nov 14 → Nov 17)

The goal of this phase is *correctness*, not accuracy. A DEQ whose gradients
provably match finite differences is the foundation everything else rests on.

### Build

| Module | What it does |
| --- | --- |
| `deq/solvers.py` | `fixed_point_solve`, `anderson_solve` — forward fixed-point solvers, returning the solution plus residual history |
| `deq/mlp_deq.py` | `f(z,x) = ReLU(Wz + Ux + b)`, its forward pass, and its hand-derived Jacobian-vector products |
| `deq/backward.py` | Exact implicit gradient: solve `u = uJ + dl/dz*`, then apply to `df/dtheta` |
| `deq/gradcheck.py` | Central-difference check of every parameter gradient |
| `experiments/train_mnist_numpy.py` | SGD/Adam training loop, logs accuracy and solver iteration counts |

No autograd anywhere in Phase 1 — every derivative is written out by hand.
That is the part of the assignment being graded on this track.

### Checks that must pass before the report

1. Max relative gradient error vs central differences below `1e-5` for `W`,
   `U`, `b` and the output layer.
2. Anderson reaches a residual of `1e-3` in fewer iterations than plain
   fixed-point iteration on the same batch.
3. MNIST test accuracy above 95% — enough to show the model trains.

### Report I contents (2 pages)

Summary · what was built (layer, both solvers, hand-derived backward pass) ·
gradient-check table · MNIST accuracy and solver-iteration table · problems hit
· plan for Phase 2.

### Day by day

- **Nov 14** — solvers and forward pass, residual plots working.
- **Nov 15** — backward pass derived on paper, then coded; gradient check passing.
- **Nov 16** — MNIST training runs, both solvers, results saved to `results/`.
- **Nov 17** — fill `reports/report1.tex`, build, submit.

---

## Phase 2 — gradient comparison (Nov 18 → Dec 1) — DONE, scope changed

**Planned:** the comparison on a convolutional DEQ on CIFAR-10 in PyTorch.
**Delivered:** the same comparison on the Phase 1 fully connected model on
MNIST. The conv port did not happen and moved to Phase 3; Report II,
Section 4 states this.

### Built

| Module | What it does |
| --- | --- |
| `deq/unrolled.py` | Weight-tied baseline applying the layer K times, hand-derived backprop, verified to 4.9e-7 |
| `experiments/compare_gradients.py` | Exact / Neumann k=1..5 / Jacobian-free / unrolled under one fixed forward solver |

The three backward modes already existed in `deq/mlp_deq.py` from Phase 1.

### Result

Cosine similarity to the exact gradient spans 0.80 (Jacobian-free) to 1.00,
but test accuracy spans only 0.71 points, so gradient fidelity and accuracy
are only loosely coupled. DEQ variants use 3.0-3.8 MB against 7.4 MB for the
unrolled baseline at K=20. Everything is in
`results/gradient_comparison.json`.

## Phase 3 — conv port, ablations, final report (Dec 2 → Dec 8) — DONE

Phase 3 carried the convolutional port that slipped from Phase 2 as well as
the planned ablations.

**Delivered.** The PyTorch conv DEQ with a custom `autograd.Function`, its
implicit gradient verified against backprop through 60 unrolled steps
(cosine 1.000000); the four-method comparison on CIFAR-10; three seeds on the
MNIST headline rows; and ablations on solver tolerance and Anderson memory.

**Headline result.** The DEQ stores 203 MB of activations against 1278 MB
unrolled, a 6.3x reduction. But the weak coupling between gradient fidelity
and accuracy found on MNIST does *not* carry over: the same approximations
cost 0.60-1.10 points on the convolutional model against 0.08-0.61 on MNIST,
so Progress Report II's conclusion was a property of the easy task. The final
report says so.

**One bug worth recording.** The CIFAR-10 mirror stores images sorted by
class, so taking a subset with a slice silently produced a 2-class problem
that trained to "91% accuracy". `scripts/get_cifar.py` now shuffles at cache
time with a fixed seed.

### Environment, checked on Dec 1

| Question | Answer |
| --- | --- |
| PyTorch available? | Yes — installs from PyPI; 2.15.0, CPU only, 2 threads |
| Conv DEQ fast enough? | ~1.4 s/step at 32x32, batch 128, 12 solver iterations |
| CIFAR-10 reachable? | Only via GitHub clone (`YoongiKim/CIFAR-10-images`); every dataset host is blocked |

Two consequences. Full CIFAR-10 is ~9 min/epoch, too slow for four methods
interactively, so the comparison runs on a 10k subset over 3 epochs (~25 min
for all four). And that mirror stores CIFAR-10 as **JPEG**, so it is lossily
compressed: fine for comparing methods that all see identical data, but it
must be stated in the report and absolute accuracy will not match published
CIFAR-10 numbers.

### Build

| Module | What it does |
| --- | --- |
| `deq/torch_layer.py` | Conv equilibrium layer: two 3x3 convs, group norm, input injection |
| `deq/torch_deq.py` | Custom `torch.autograd.Function` — solver in forward, implicit gradient in backward |
| `scripts/get_cifar.py` | Clone-and-cache CIFAR-10 into a .npz |
| `experiments/train_cifar.py` | The four-method comparison, instrumented like Phase 2 |

Verify the custom backward against autograd on a tiny unrolled case before
trusting any CIFAR number.

### Experiments

- The four-method comparison repeated on CIFAR-10, to test whether the weak
  coupling between gradient fidelity and accuracy survives a harder task.
- Three seeds for the MNIST headline rows, so Report II's differences get
  error bars. Report II notes a single seed cannot separate them.
- Solver tolerance: 1e-2, 1e-3, 1e-4. Anderson memory: m = 2, 5, 10.
- Forward iteration count over training; add Jacobian regularization if it
  grows, and show before/after.

### Report contents (5 pages)

Introduction, related works, methodology, experimental results, conclusions —
the five sections the assignment names. `reports/final.tex` already has them.

### What actually happened

All of Phase 3 ran on Dec 7, the day before the deadline, rather than across
the week as planned. It fit only because the environment had been checked in
advance on Dec 1 (PyTorch installs, conv DEQ speed, CIFAR-10 reachable); had
any of those failed on the 7th there would have been no time to recover.

## Standing rules

- **Results are files, not notebook output.** Every run writes a JSON file to
  `results/` with its config and numbers. Tables and figures are generated from
  those files, so a rerun never means retyping a table.
- **Verify the references before each submission.** The entries in
  `reports/refs.bib` were written from memory. Confirm authors, venue and year
  against the real papers.
- **Check the page count before submitting:** `make check` in `reports/` prints
  it for every document. Limits are 2, 2 and 5 pages at 11 pt.
- **Commit after every working change**, so a broken experiment is one `git
  checkout` away from the last good state.
