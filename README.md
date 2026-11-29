# Conflict-Aware Bounded-Relaxed Safety Control for UAV Navigation

A CLF–CBF–QP framework that restores feasibility in cluttered environments
**without giving up a safety guarantee**.

This repository contains the theory, controller, simulation environment, and
experiment pipeline behind the paper *“Conflict-Aware Bounded-Relaxed Safety
Control for UAV Navigation in Cluttered Environments”* (NLPVR 2026).

---

## The problem

In a CLF–CBF–QP controller, stability and safety are imposed as constraints on
the same control input. When the goal lies behind an obstacle, the two
constraints can become geometrically inconsistent and the QP is **infeasible** —
the UAV deadlocks even though a safe path exists.

The standard fix is to add a slack variable to the CBF constraint. That restores
feasibility but destroys forward invariance: there is no longer any bound on how
far the system may enter the safety margin.

## The method

Instead of removing the guarantee, the method **relaxes the definition of the
safe set by a bounded amount**:

- **Conflict metric** `c(x) ∈ [0, 2]` quantifies how strongly the CLF and CBF
  directions disagree at the current state.
- **Bounded relaxation law**

  ```
  δ(x) = δ_max · c(x) / (c(x) + λ)
  ```

  which is smooth, monotone in conflict, and strictly bounded: `0 ≤ δ(x) < δ_max`.
- **Theorem 1 (relaxed forward invariance).** Under the relaxed HOCBF constraint,
  the barrier satisfies `h(x(t)) ≥ −ε` for all `t ≥ 0`, with

  ```
  ε = δ_max / (α₁ α₂)
  ```

- **Theorem 2 (physical safety).** If `ε < d_safe − d_collision`, the vehicle
  never reaches the physical collision boundary.
- **Circulation bias** injects a tangential component near the barrier boundary
  to break geometric deadlocks without increasing the relaxation bound.

The result is a *quantified* worst-case safety budget rather than an
unquantified one.

## Results

Monte Carlo, 50 trials per method, `forced_relaxation` scenario (the QP is
infeasible for a strict CBF at the gate centerline):

| Method | Success | CBF violation | Min. obstacle dist. [m] | Path efficiency |
|---|---:|---:|---:|---:|
| Baseline QP (hard CBF) | 0.0% | 0.000 | 0.250 | 0.933 |
| Fixed slack QP | 0.0% | 0.000 | 1.143 | 0.233 |
| Fixed relaxation | 100.0% | 0.081 | 0.209 | 0.979 |
| Conflict-aware, no circulation | 100.0% | 0.060 | 0.213 | 0.975 |
| **Full method (ours)** | **100.0%** | **0.043** | **0.243** | 0.906 |

Theorem 1 was verified on 4/4 scenarios: the worst observed barrier value stayed
inside the certified tube (`h ≥ −0.10 m²`). Theorem 2’s predicted critical
`δ_max ≈ 1.00` matched the experimentally observed safety transition at
`δ_max ≈ 1.07`. Full numbers are in
[`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md); raw outputs are under
[`results/`](results/).

The trade-off is visible and intentional: the proposed controller gives up a
small amount of path efficiency (0.906 vs 0.979) in exchange for the lowest
barrier violation and the largest safety margin among all relaxation-based
methods.

## Repository layout

```
.
├── barriers/          # HOCBF, CLF, and 3D conflict-metric constructions
├── controllers/       # Proposed controller + baselines (slack, priority, MPC, APF, learned CBF)
├── dynamics/          # 3D double-integrator UAV model with drag, wind, and limits
├── simulation/        # 3D environment, scenarios, episode runner
├── evaluation/        # Monte Carlo, metrics, failure analysis, statistics, sensitivity
├── theory/            # Closed-form proofs/verification of Theorems 1 and 2
├── visualization/     # 3D trajectory plotting
├── experiments/       # Paper pipeline, theorem verification, ablation, cross-scenario runs
├── results/           # Committed results of the reported runs (JSON/CSV/figures)
├── docs/              # Theory note, experiment report, abstract, paper figures
├── tests/             # Unit and smoke tests
└── demo.py            # One-episode, 30-second demonstration
```

## Installation

Python 3.8+ is supported. The reported runs used Python 3.8 with NumPy 1.24, SciPy 1.10, CVXPY 1.5.3, and Matplotlib 3.7; the code also compiles under 3.12.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The QP layer uses [CVXPY](https://www.cvxpy.org/) with the OSQP solver.

## Quick start

Run one episode of the hard-CBF baseline and the proposed controller on the
deadlock-prone `forced_relaxation` scenario:

```bash
python demo.py
```

This prints a comparison table and writes a trajectory plot plus a JSON summary
to `demo_output/`. Expect roughly 30–60 seconds on a laptop CPU.

```bash
pytest -q          # theory, relaxation-law, and controller smoke tests
```

## Reproducing the paper

```bash
# Fast smoke run (5 Monte Carlo trials per method)
python experiments/paper_experiments.py --quick

# Full pipeline: Parts A–D (≈ 50 trials/cell; takes substantially longer)
python experiments/paper_experiments.py

# Individual pieces
python experiments/theorem_verification.py --scenario forced_relaxation
python experiments/ablation_study.py
python experiments/full_evaluation.py --quick
```

Every run uses fixed seeds and writes a timestamped directory; no metrics are
hand-entered. The committed `results/` folder contains the outputs of the full
run reported in the paper.

## Scope and limitations

- This is a **simulation study**. The dynamics are a 3D double integrator with
  drag and acceleration limits, not a full 6-DoF rigid-body model, and the code
  is not flight-certified.
- The safety guarantee is conditional on the stated assumptions (bounded
  relaxation, HOCBF gains, and `ε < d_safe − d_collision`).
- The learned-CBF and MPC baselines are simplified reference implementations
  included for comparison, not tuned state-of-the-art systems.
- Legacy 2D development scripts and manuscript-generation scripts are
  intentionally not part of this release.

## Citation

```bibtex
@inproceedings{peng2026conflict,
  title     = {Conflict-Aware Bounded-Relaxed Safety Control for UAV Navigation in Cluttered Environments},
  author    = {Peng, Zaixiao},
  booktitle = {2026 International Conference on Natural Language Processing, Vision and Robotics (NLPVR)},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
