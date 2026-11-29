# Paper

**Title:** Conflict-Aware Bounded-Relaxed Safety Control for UAV Navigation in Cluttered Environments

**Author:** Zaixiao Peng

**Venue:** 2026 International Conference on Natural Language Processing, Vision and Robotics (NLPVR 2026), Hong Kong, October 2026.

## Abstract

Control Barrier Functions (CBFs) provide safety guarantees within QP-based
controllers, but classical CBF-QP formulations become infeasible when multiple
safety constraints conflict in dense obstacle scenarios, producing deadlock. We
propose a conflict-aware bounded-relaxed safety control framework that restores
QP feasibility through selectively activated and explicitly bounded relaxation
of CBF constraints. Unlike conventional slack formulations that permit
unconstrained safety degradation, barrier violations are confined within a
prescribed tolerance with a provable relaxed-safety bound. A conflict-aware
mechanism adaptively invokes relaxation only under high-conflict conditions,
while a circulation bias mitigates geometric deadlock.

We prove that the barrier function remains within a certified safety tube
(`h ≥ −ε`) and derive sufficient conditions for collision avoidance under
bounded relaxation. Monte Carlo simulations across multiple cluttered scenarios
demonstrate feasibility restoration from 0% to 100% success on deadlock-prone
benchmarks, with conflict-aware modulation preserving larger safety margins than
uniform relaxation. The theoretical bound (`h ≥ −0.10 m²`) is satisfied on 100%
of trajectories.
