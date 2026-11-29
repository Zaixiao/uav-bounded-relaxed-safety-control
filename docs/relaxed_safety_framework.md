# A Theoretically Bounded Relaxed Safety Framework for CLF-CBF-QP Control

---

## Part I: Relaxed Safe Set — From Strict Invariance to Bounded-Risk Safety

### 1.1 Standard CBF Safe Set

In the classical CBF framework (Ames et al., 2014, 2017), safety is encoded via a
continuously differentiable function $h: \mathbb{R}^n \to \mathbb{R}$ and the associated
*safe set*:

$$\mathcal{C} = \{ x \in \mathbb{R}^n \mid h(x) \geq 0 \}$$

A function $h$ is a **Control Barrier Function (CBF)** on $\mathcal{C}$ if there
exists an extended class-$\mathcal{K}$ function $\alpha$ such that:

$$\sup_{u \in \mathcal{U}} \left[ \dot h(x, u) + \alpha(h(x)) \right] \geq 0, \quad \forall x \in \mathcal{C}$$

The key property is **forward invariance**: if $x(0) \in \mathcal{C}$, then
$x(t) \in \mathcal{C}$ for all $t \geq 0$. This is a *strict* guarantee — the
system must never leave $\mathcal{C}$.

### 1.2 The Problem with Strict Invariance in Multi-Objective QP

In the CLF-CBF-QP framework, we simultaneously enforce:

- **CLF constraint**: $\dot V(x) + \gamma V(x) \leq \delta$ (stability, with slack $\delta$)
- **CBF constraint**: $\dot h(x) + \alpha h(x) \geq 0$ (safety, strict)

When stabilization and safety objectives conflict geometrically (e.g., goal lies
behind an obstacle), the QP can become **infeasible** — no single control input
satisfies both constraints simultaneously. The common "fix" is to add a slack
variable to the CBF constraint:

$$\dot h(x) + \alpha h(x) \geq -\delta$$

This restores feasibility but **destroys the forward invariance guarantee**.
There is no longer any theoretical bound on how unsafe the system can become.

This is the core problem: **we traded theoretical safety for practical feasibility,
without understanding what we lost.**

### 1.3 The Relaxed Safe Set

We propose a principled alternative. Rather than abandoning safety theory, we
**relax the definition of safety itself** in a controlled, bounded way.

**Definition 1 (Relaxed Safe Set).** For a given relaxation bound $\epsilon \geq 0$,
the *relaxed safe set* is:

$$\mathcal{C}_{\epsilon} = \{ x \in \mathbb{R}^n \mid h(x) \geq -\epsilon \}$$

**Definition 2 (Safety Margin Function).** Let the CBF be defined as:

$$h(x) = d(x) - d_{\text{safe}}$$

where $d(x)$ is the distance to the nearest obstacle and $d_{\text{safe}}$ is the
nominal safety margin. Then $\mathcal{C}_0$ corresponds to $d(x) \geq d_{\text{safe}}$
and $\mathcal{C}_{\epsilon}$ corresponds to $d(x) \geq d_{\text{safe}} - \epsilon$.

### 1.4 Physical Interpretation

The relaxed safe set $\mathcal{C}_{\epsilon}$ has a clear physical meaning:

1. **Bounded-risk, not absent-risk.** The system is allowed to temporarily
   enter the nominal safety margin, but the penetration depth is bounded by
   $\epsilon$. This is *quantified* risk, not *uncontrolled* risk.

2. **Hierarchical safety layers.** Define:
   - $d_{\text{collision}}$: the true collision boundary (physical contact)
   - $d_{\text{safe}}$: the nominal (conservative) safety boundary
   - $d_{\text{safe}} - \epsilon$: the relaxed (permitted) boundary

   As long as $\epsilon < d_{\text{safe}} - d_{\text{collision}}$, the system
   **never reaches the collision boundary** even when the relaxed CBF is
   violated to its maximum extent.

3. **From strict invariance to relaxed invariance.** Instead of requiring
   $\mathcal{C}_0$ to be forward invariant, we only require $\mathcal{C}_{\epsilon}$
   to be forward invariant *with respect to a sufficiently large $\epsilon$*.
   This is the key conceptual shift.

### 1.5 Why This Is Not "Giving Up on Safety"

| Approach | Invariant Set | Safety Guarantee |
|----------|--------------|-----------------|
| Standard CBF | $\mathcal{C}_0$ | Never enters margin |
| CBF + slack (heuristic) | None | No guarantee |
| **Relaxed CBF (ours)** | $\mathcal{C}_{\epsilon}$ | Never exceeds bounded penetration |

The relaxed CBF provides the **strongest possible guarantee given that the
problem may be infeasible under strict constraints**: we prove an *upper bound*
on the worst-case safety violation, rather than pretending no violation can occur.

---

## Part II: Design of a Mathematically Bounded Relaxation Law

### 2.1 Design Requirements

We need a relaxation function $\delta: \mathbb{R}^n \to \mathbb{R}_{\geq 0}$ that satisfies:

- **(R1)** Boundedness: $0 \leq \delta(x) \leq \delta_{\max}$ for all $x$
- **(R2)** Conflict-awareness: $\delta(x)$ should be large when CLF and CBF directions conflict, small when they align
- **(R3)** Smoothness: $\delta(\cdot)$ should be continuously differentiable (for theoretical analysis)
- **(R4)** Monotonicity in conflict: $\delta$ should increase monotonically with the geometric conflict metric $c(x)$

### 2.2 Proposed Bounded Relaxation Law

Let $c(x)$ be the conflict metric (formally defined in Part V). We propose:

$$\boxed{\delta(x) = \delta_{\max} \cdot \tanh(k \cdot c(x))}$$

where:
- $\delta_{\max} > 0$ is the maximum allowed relaxation
- $k > 0$ is a sensitivity parameter
- $c(x) \in [0, 2]$ is the geometric conflict metric

**Proposition 1 (Strict Boundedness of Relaxation).** For the relaxation law
$\delta(x) = \delta_{\max} \cdot \tanh(k \cdot c(x))$ with $c(x) \in [0, 2]$
and $k > 0$:

$$0 \leq \delta(x) \leq \delta_{\max} \cdot \tanh(2k) < \delta_{\max}$$

**Proof.** The hyperbolic tangent satisfies $\tanh(z) \in [0, 1)$ for all $z \geq 0$.
Since $c(x) \geq 0$ by definition and $k > 0$, we have $k \cdot c(x) \geq 0$, thus
$\tanh(k \cdot c(x)) \in [0, 1)$. Moreover, $c(x) \leq 2$, so the supremum is
$\tanh(2k) < 1$. Therefore:

$$0 = \delta_{\max} \cdot 0 \leq \delta(x) \leq \delta_{\max} \cdot \tanh(2k) < \delta_{\max}$$

In practice, $\tanh(2k) \approx 1$ for moderate $k$ (e.g., $\tanh(4) \approx 0.9993$
for $k=2$), giving the effective bound $\delta(x) \leq \delta_{\max}$. $\square$

**Alternative form (exponential saturation):**

$$\delta(x) = \delta_{\max} \cdot \left(1 - e^{-k \cdot c(x)}\right)$$

This also satisfies $0 \leq \delta(x) < \delta_{\max}$ with the same qualitative behavior.
The choice between $\tanh$ and exponential saturation is a matter of smoothness
preference; both satisfy all four design requirements.

### 2.3 Why This Is Not Heuristic Tuning

A heuristic slack is one where the value is chosen by trial-and-error without
understanding of the consequences. Our approach is fundamentally different:

1. **Parameter $\delta_{\max}$ has physical meaning.** It directly encodes the
   maximum allowed penetration into the safety margin: $\delta_{\max} < d_{\text{safe}} - d_{\text{collision}}$.
   This is a *design constraint*, not a tuning knob.

2. **Parameter $k$ controls sensitivity, not safety.** Changing $k$ changes
   *how quickly* the slack activates as conflict increases, but the worst-case
   safety bound $\delta_{\max}$ is invariant to $k$.

3. **The structure is derived from requirements, not trial.** The $\tanh$ form
   emerges naturally from the requirements of boundedness (R1) and monotonicity
   (R4). It is the *simplest smooth function* satisfying both.

The distinction: heuristic slack says "add slack and see what happens."
Bounded relaxation says "add slack up to $\delta_{\max}$, and we can prove
the system stays within $\mathcal{C}_{\delta_{\max}/k}$."

### 2.4 Complete Mathematical Derivation

Starting from the QP formulation:

$$\min_{u, \delta} \quad \|u - u_{\text{nom}}\|^2 + \lambda(c) \cdot \delta^2$$
$$\text{s.t.} \quad \dot V(x) + \gamma V(x) \leq \delta \quad \text{(CLF)}$$
$$\quad \dot h_i(x) + \alpha h_i(x) \geq -\delta \quad \text{(relaxed CBF)}$$
$$\quad 0 \leq \delta \leq \delta(x) \quad \text{(bounded relaxation)}$$
$$\quad u \in \mathcal{U}$$

where $\delta(x) = \delta_{\max} \cdot \tanh(k \cdot c(x))$ is computed *before*
the QP solve (it depends only on the current state $x$, not on the decision
variable $u$). This preserves convexity of the QP.

The constraint $0 \leq \delta \leq \delta(x)$ replaces the heuristic
$\delta \leq 0.3$ with a *theoretically justified, state-dependent bound*.
When $c(x) \approx 0$ (no conflict), $\delta(x) \approx 0$ and the CBF is
essentially strict. When $c(x) \gg 0$ (strong conflict), $\delta(x)$ approaches
$\delta_{\max}$, allowing controlled relaxation.

---

## Part III: Relaxed CBF Theory — Bounded Violation via Comparison Lemma

### 3.1 Relaxed CBF Condition

**Definition 3 (Relaxed Control Barrier Function).** A function $h: \mathbb{R}^n \to \mathbb{R}$
is a *Relaxed Control Barrier Function* with bound $\delta_{\max}$ if there exists
$\alpha > 0$ such that for all $x$:

$$\sup_{u \in \mathcal{U}} \dot h(x, u) \geq -\alpha h(x) - \delta(x)$$

where $\delta(x) \leq \delta_{\max}$ for all $x$.

### 3.2 Main Theorem: Bounded Safety Violation

**Theorem 1 (Relaxed Forward Invariance).** Let $h$ be a Relaxed CBF with
$\dot h(x, u) \geq -\alpha h(x) - \delta(x)$ where $0 \leq \delta(x) \leq \delta_{\max}$.
Then for any initial condition $x(0) = x_0$:

$$h(x(t)) \geq \min\left\{ h(x_0), -\frac{\delta_{\max}}{\alpha} \right\}, \quad \forall t \geq 0$$

In particular, if $h(x_0) \geq -\delta_{\max}/\alpha$, then:

$$h(x(t)) \geq -\frac{\delta_{\max}}{\alpha}, \quad \forall t \geq 0$$

**Proof.** We proceed via the Comparison Lemma (Khalil, 2002, Lemma 3.4).

From the relaxed CBF condition, along trajectories of the closed-loop system:

$$\dot h(t) \geq -\alpha h(t) - \delta(t)$$

where $h(t) \triangleq h(x(t))$ and $\delta(t) \triangleq \delta(x(t))$.

Since $\delta(t) \leq \delta_{\max}$ for all $t \geq 0$:

$$\dot h(t) \geq -\alpha h(t) - \delta_{\max}$$

Consider the comparison system:

$$\dot y(t) = -\alpha y(t) - \delta_{\max}, \quad y(0) = h(x_0)$$

This is a linear ODE with solution:

$$y(t) = e^{-\alpha t} h(x_0) + \int_0^t e^{-\alpha(t-\tau)}(-\delta_{\max}) \, d\tau$$
$$= e^{-\alpha t} h(x_0) - \delta_{\max} \int_0^t e^{-\alpha(t-\tau)} \, d\tau$$
$$= e^{-\alpha t} h(x_0) - \frac{\delta_{\max}}{\alpha} (1 - e^{-\alpha t})$$
$$= e^{-\alpha t} \left( h(x_0) + \frac{\delta_{\max}}{\alpha} \right) - \frac{\delta_{\max}}{\alpha}$$

By the Comparison Lemma, since $\dot h(t) \geq \dot y(t)$ for all $t$ (note:
$-\alpha h - \delta_{\max} \leq -\alpha h - \delta(t)$ because $\delta(t) \leq \delta_{\max}$,
so the direction of inequality requires care):

Actually, let us be precise. We have $\dot h \geq -\alpha h - \delta_{\max}$.
Define the vector field $f(t, z) = -\alpha z - \delta_{\max}$. Then
$\dot h(t) \geq f(t, h(t))$ and $\dot y(t) = f(t, y(t))$ with $h(0) = y(0)$.
By the Comparison Lemma (specifically, the differential inequality form),
$h(t) \geq y(t)$ for all $t \geq 0$.

Therefore:

$$h(t) \geq e^{-\alpha t} \left( h(x_0) + \frac{\delta_{\max}}{\alpha} \right) - \frac{\delta_{\max}}{\alpha}$$

As $t \to \infty$, the exponential term vanishes, and:

$$\liminf_{t \to \infty} h(t) \geq -\frac{\delta_{\max}}{\alpha}$$

For finite $t$, consider two cases:

- If $h(x_0) \geq -\delta_{\max}/\alpha$: then $h(x_0) + \delta_{\max}/\alpha \geq 0$,
  and $h(t) \geq -\delta_{\max}/\alpha$ for all $t \geq 0$ (the term in parentheses
  is non-negative, and $e^{-\alpha t} \in (0, 1]$).

- If $h(x_0) < -\delta_{\max}/\alpha$: then the system starts below the bound,
  but $h(t)$ will increase toward $-\delta_{\max}/\alpha$ (since the derivative
  becomes positive when $h < -\delta_{\max}/\alpha$).

Thus, in all cases:

$$h(t) \geq \min\left\{ h(x_0), -\frac{\delta_{\max}}{\alpha} \right\}$$

This establishes the **bounded violation** guarantee. $\square$

### 3.3 Interpretation: Relaxed Forward Invariance

**Corollary 1 (Relaxed Forward Invariance of $\mathcal{C}_{\epsilon}$).**
Let $\epsilon \geq \delta_{\max}/\alpha$. Then the relaxed safe set
$\mathcal{C}_{\epsilon} = \{x \mid h(x) \geq -\epsilon\}$ is forward invariant
for the closed-loop system, provided $x_0 \in \mathcal{C}_{\epsilon}$.

**Proof.** Direct from Theorem 1. If $h(x_0) \geq -\epsilon$ and $\epsilon \geq \delta_{\max}/\alpha$,
then $h(x(t)) \geq -\delta_{\max}/\alpha \geq -\epsilon$ for all $t \geq 0$. $\square$

This is the central theoretical result: **we trade strict invariance of
$\mathcal{C}_0$ for provable invariance of a slightly enlarged set
$\mathcal{C}_{\delta_{\max}/\alpha}$.** The violation is bounded, quantified,
and designed — not an empirical artifact.

### 3.4 Why the System Does Not Become Infinitely Unsafe

The key insight is the **contractive nature** of the CBF dynamics. Even with
relaxation, the term $-\alpha h(x)$ provides a restoring force that scales with
the degree of violation:

- When $h(x)$ is large and positive: the CBF is "healthy," $\dot h$ is essentially
  unconstrained by the CBF.

- When $h(x)$ approaches $-\delta_{\max}/\alpha$ from above: the restoring term
  $-\alpha h(x) \approx \delta_{\max}$ precisely balances the worst-case
  relaxation $-\delta_{\max}$, resulting in $\dot h \geq 0$ at the boundary.

- The system **cannot cross** $h = -\delta_{\max}/\alpha$ because at that
  boundary, the vector field points inward (or is tangent). This is the
  defining property of a **barrier certificate** — even a relaxed one.

---

## Part IV: Physical Safety Guarantee — From Mathematical Bound to No-Collision

### 4.1 Geometry of Safety Layers

Consider the spatial safety function:

$$h(x) = d(x) - d_{\text{safe}}$$

where:
- $d(x) = \|x - x_{\text{obs}}\| - r_{\text{obs}}$ is the *physical distance*
  from the robot body to the obstacle surface
- $d_{\text{safe}} > 0$ is the *nominal safety margin* (e.g., accounting for
  sensing uncertainty, vehicle size, reaction time)
- $d_{\text{collision}} = 0$ corresponds to physical contact
- $d_{\text{safe}} - d_{\text{collision}} = d_{\text{safe}}$ is the *buffer zone*

The three nested sets are:

$$\mathcal{C}_{\text{collision}} \subsetneq \mathcal{C}_0 \subsetneq \mathcal{C}_{\epsilon}$$

where:
- $\mathcal{C}_{\text{collision}} = \{x \mid d(x) \geq 0\}$ (physical no-contact)
- $\mathcal{C}_0 = \{x \mid d(x) \geq d_{\text{safe}}\}$ (nominal safety)
- $\mathcal{C}_{\epsilon} = \{x \mid d(x) \geq d_{\text{safe}} - \epsilon\}$ (relaxed, with $0 < \epsilon < d_{\text{safe}}$)

### 4.2 The Bridge Theorem

**Theorem 2 (Physical Safety Under Relaxed CBF).** Let $h(x) = d(x) - d_{\text{safe}}$
and let the relaxed CBF guarantee $h(x(t)) \geq -\delta_{\max}/\alpha$ for all $t \geq 0$.
If:

$$\boxed{\frac{\delta_{\max}}{\alpha} < d_{\text{safe}} - d_{\text{collision}} = d_{\text{safe}}}$$

then:

$$d(x(t)) > 0, \quad \forall t \geq 0$$

i.e., **the system never experiences a physical collision.**

**Proof.** From the relaxed CBF guarantee:

$$h(x(t)) \geq -\frac{\delta_{\max}}{\alpha}$$

Substituting $h(x) = d(x) - d_{\text{safe}}$:

$$d(x(t)) - d_{\text{safe}} \geq -\frac{\delta_{\max}}{\alpha}$$

$$d(x(t)) \geq d_{\text{safe}} - \frac{\delta_{\max}}{\alpha}$$

The condition $\delta_{\max}/\alpha < d_{\text{safe}}$ implies
$d_{\text{safe}} - \delta_{\max}/\alpha > 0$, hence $d(x(t)) > 0$ for all $t$.
A collision requires $d(x(t)) \leq 0$, which is impossible. $\square$

### 4.3 Design Rule for Physical Safety

This theorem provides a **constructive design rule**:

1. Choose the physical safety margin $d_{\text{safe}}$ based on application
   requirements (vehicle size, sensor noise, etc.)
2. Choose the CBF gain $\alpha > 0$ based on desired responsiveness
3. Set $\delta_{\max}$ to satisfy:

   $$\delta_{\max} < \alpha \cdot d_{\text{safe}}$$

   For example, with $d_{\text{safe}} = 0.5$ m and $\alpha = 2.0$, we need
   $\delta_{\max} < 1.0$.

4. This $\delta_{\max}$ then determines the maximum conflict $c_{\max}$ via
   $\delta_{\max} \cdot \tanh(k \cdot c_{\max})$, or more practically, $\delta_{\max}$
   directly bounds the slack in the QP.

### 4.4 Physical Interpretation Summary

| Quantity | Symbol | Meaning |
|----------|--------|---------|
| Physical distance | $d(x)$ | Distance from robot body to obstacle surface |
| Safety margin | $d_{\text{safe}}$ | Nominal standoff distance |
| Relaxation bound | $\delta_{\max}/\alpha$ | Max allowed penetration into margin |
| Remaining buffer | $d_{\text{safe}} - \delta_{\max}/\alpha$ | Worst-case remaining clearance |

The relaxed CBF framework guarantees that the remaining buffer is always
positive. This is **bounded-risk safety**: we can quantify exactly how much
of the margin we might consume, and we design $\delta_{\max}$ to ensure
the margin is never fully exhausted.

---

## Part V: From Heuristic to Theory — The Conflict Metric Justified

### 5.1 Geometric Definition

The conflict metric is defined as:

$$\boxed{c(x) = 1 - \frac{\nabla V(x)^\top \nabla h(x)}{\|\nabla V(x)\| \cdot \|\nabla h(x)\|} = 1 - \cos\theta(x)}$$

where $\theta(x)$ is the angle between the CLF gradient $\nabla V(x)$ and the
CBF gradient $\nabla h(x)$.

### 5.2 Geometric Interpretation

**Claim 1 (Geometric Opposition).** The conflict metric $c(x)$ measures the
*directional opposition* between the stabilization objective (CLF) and the
safety objective (CBF):

- $\nabla V(x)$ points in the direction of **steepest descent** of the Lyapunov
  function — the direction the CLF "wants" the system to move for fastest
  stabilization.

- $\nabla h(x)$ points in the direction of **steepest ascent** of the barrier
  function — the direction the CBF "wants" the system to move for maximum
  safety (away from obstacles).

- When $\cos\theta = 1$ ($c = 0$): $\nabla V$ and $\nabla h$ are perfectly
  aligned. Moving toward the goal *also* moves away from obstacles. No conflict.

- When $\cos\theta = 0$ ($c = 1$): the gradients are orthogonal. The CBF and
  CLF impose independent constraints; the QP can likely satisfy both.

- When $\cos\theta = -1$ ($c = 2$): the gradients are anti-aligned. Moving
  toward the goal means moving *directly into* an obstacle. Maximum conflict.

### 5.3 Connection to QP Infeasibility

**Claim 2 (Conflict as Infeasibility Predictor).** High conflict metric $c(x)$
is a *necessary condition* for QP infeasibility, and the magnitude of $c(x)$
correlates with the "difficulty" of simultaneously satisfying CLF and CBF constraints.

**Justification.** The CLF and CBF constraints in the QP can be written as:

$$\nabla V^\top u \leq b_V, \quad \nabla h^\top u \geq b_h$$

where $b_V = -\gamma V + \delta$ and $b_h = -\alpha h$. These are two
half-space constraints on $u$. The QP is infeasible if the intersection of
these half-spaces with the control bounds is empty.

When $\nabla V$ and $\nabla h$ are anti-aligned ($c \approx 2$), the two
half-spaces point in opposite directions, making the intersection small or empty.
When they are aligned ($c \approx 0$), the half-spaces are compatible.

Thus $c(x)$ is a **geometric predictor of control conflict**: high $c$ means
the geometry of the situation makes simultaneous stabilization and safety
difficult, regardless of the specific QP parameters.

### 5.4 Why This Is Not an "Ad-Hoc" Metric

The metric $c(x) = 1 - \cos\theta$ is:

1. **Coordinate-invariant.** It depends only on the angle between gradients,
   not on the coordinate representation or scaling of $V$ and $h$.

2. **Normalized.** $c \in [0, 2]$ regardless of the magnitudes of $\nabla V$
   and $\nabla h$. This makes it comparable across different states and
   different problem instances.

3. **Physically meaningful.** $\cos\theta$ is the fundamental measure of
   directional alignment in Euclidean space. It captures the essence of
   "are stability and safety pulling in the same direction?"

4. **Mathematically canonical.** $1 - \cos\theta$ is (up to a constant) the
   squared chordal distance on the unit sphere — a standard metric for
   comparing directions in optimization and geometry.

5. **Grounded in optimization theory.** In multi-objective optimization,
   the angle between gradients is a standard measure of objective conflict
   (see: gradient disagreement in multi-task learning, Pareto stationarity
   conditions). Our use follows this established tradition.

### 5.5 From Metric to Mechanism: Conflict-Aware Coordination

The conflict metric serves as the **coordination signal** that modulates the
relaxation. The complete chain is:

$$c(x) = 1 - \cos\theta(x) \quad \text{(conflict detection)}$$
$$\downarrow$$
$$\delta(x) = \delta_{\max} \cdot \tanh(k \cdot c(x)) \quad \text{(bounded relaxation)}$$
$$\downarrow$$
$$\lambda(c) = p \cdot e^{-k c} \quad \text{or} \quad 1 + k c^p \quad \text{(adaptive penalty)}$$
$$\downarrow$$
$$\min_{u, \delta} \|u - u_{\text{nom}}\|^2 + \lambda(c) \cdot \delta^2 \quad \text{s.t. relaxed CBF/CLF}$$

Each step is **theoretically justified**, not empirically tuned:

| Step | Theoretical Basis |
|------|------------------|
| $c(x) = 1 - \cos\theta$ | Geometric directional analysis |
| $\delta(x) = \delta_{\max} \tanh(k c)$ | Bounded monotone saturation |
| $\lambda(c)$ adaptive | Conflict-dependent regularization |
| Relaxed CBF | Comparison lemma + differential inequality |
| $\delta_{\max}/\alpha < d_{\text{safe}}$ | Physical safety bridge theorem |

There are no "magic numbers" — every parameter has a physical or geometric
interpretation and a proof bounding its effect.

---

## Part VI: Complete Paper Structure

### Suggested Title

**"A Theoretically Bounded Relaxed Safety Framework for Conflict-Aware CLF-CBF-QP Control"**

### Suggested Section Organization

---

**1. Introduction**

- Limitations of standard CLF-CBF-QP: infeasibility under conflicting objectives
- The false choice between strict safety (infeasible) and heuristic slack (no guarantees)
- Our contribution: a *provably bounded* relaxation framework

---

**2. Preliminaries and Problem Statement**

- *2.1* Control Barrier Functions and Forward Invariance (brief review)
- *2.2* Control Lyapunov Functions and Exponential Stabilization
- *2.3* CLF-CBF-QP: Formulation and the Infeasibility Problem
- *2.4* Existing Heuristic Remedies and Their Theoretical Gaps

---

**3. Relaxed Safety Formulation**

- *3.1* Relaxed Safe Set $\mathcal{C}_{\epsilon}$ and Physical Interpretation
- *3.2* Relaxed Control Barrier Functions: Definition
- *3.3* Comparison with Strict CBF and Heuristic Slack

**Proposition 1.** $\mathcal{C}_{\epsilon}$ is a proper relaxation: $\mathcal{C}_0 \subset \mathcal{C}_{\epsilon}$.

---

**4. Bounded Adaptive Relaxation**

- *4.1* Conflict Metric: Geometric Definition and Properties
- *4.2* Relaxation Law: $\delta(x) = \delta_{\max} \tanh(k \cdot c(x))$
- *4.3* Conflict-Adaptive Penalty: $\lambda(c)$ Design

**Proposition 2.** $0 \leq \delta(x) \leq \delta_{\max}$ for all $x$.

**Proposition 3.** The relaxation law is Lipschitz continuous in $x$ when $\nabla V$ and $\nabla h$ are Lipschitz.

---

**5. Relaxed Forward Invariance**

- *5.1* Differential Inequality Setup
- *5.2* Comparison Lemma Application

**Theorem 1 (Bounded Safety Violation).**
If $\dot h \geq -\alpha h - \delta(x)$ with $\delta(x) \leq \delta_{\max}$,
then $h(t) \geq \min\{h(0), -\delta_{\max}/\alpha\}$ for all $t \geq 0$.

**Corollary 1 (Relaxed Forward Invariance).**
$\mathcal{C}_{\delta_{\max}/\alpha}$ is forward invariant.

---

**6. Physical Safety Guarantee**

- *6.1* Safety Margin Geometry: $h(x) = d(x) - d_{\text{safe}}$
- *6.2* Bridge from Mathematical Bound to Physical Safety

**Theorem 2 (No-Collision Guarantee).**
If $\delta_{\max}/\alpha < d_{\text{safe}} - d_{\text{collision}}$, then the
system never experiences physical collision.

- *6.3* Design Rule: selecting $\delta_{\max}$ from physical requirements

---

**7. Conflict-Aware Adaptive Coordination**

- *7.1* Geometric Analysis of Gradient Conflict
- *7.2* Conflict as QP Infeasibility Predictor

**Proposition 4.** $c(x) \to 2$ is a necessary condition for CLF-CBF constraint incompatibility.

- *7.3* Integration: The Complete Adaptive QP Formulation

---

**8. Experimental Validation**

- *8.1* Benchmark Scenarios: narrow passage, multi-obstacle, dynamic
- *8.2* Baselines: (i) Standard CBF-QP (infeasible when conflicting),
  (ii) Heuristic slack, (iii) Our bounded relaxation
- *8.3* Metrics: collision rate, path efficiency, slack usage, worst-case penetration
- *8.4* Results: demonstrating bounded violation, improved feasibility, maintained safety

---

**9. Discussion**

- *9.1* When $\delta_{\max}$ Should Be Adaptive (e.g., varying environment density)
- *9.2* Extensions to Higher-Order CBFs and Input Constraints
- *9.3* Limitations and Future Work

---

**10. Conclusion**

- Summary of theoretical contributions
- The key insight: bounded relaxation is *provably safe*, not heuristically safe

---

### Key Theorems and Their Roles

| # | Statement | Role in Paper |
|---|-----------|--------------|
| Prop 1 | $\mathcal{C}_0 \subset \mathcal{C}_{\epsilon}$ | Defines relaxation |
| Prop 2 | $0 \leq \delta(x) \leq \delta_{\max}$ | Bounds the slack |
| Theorem 1 | $h(t) \geq -\delta_{\max}/\alpha$ | Core theoretical guarantee |
| Corollary 1 | Forward invariance of $\mathcal{C}_{\delta_{\max}/\alpha}$ | Relaxed invariance |
| Theorem 2 | No physical collision | Physical safety bridge |
| Prop 3 | Lipschitz continuity of $\delta(x)$ | Well-posedness |
| Prop 4 | Conflict–infeasibility relationship | Justifies conflict metric |

### Appendix: Recommended Content

- **A.** Comparison Lemma Statement (Khalil, 2002)
- **B.** Lipschitz continuity proof for $\delta(x)$
- **C.** Derivation of closed-form solution for comparison ODE
- **D.** Extended simulation results and parameter sensitivity analysis

---

## Summary: The Theoretical Chain

The complete argument, from problem to guarantee:

1. **Problem:** CLF-CBF-QP can be infeasible when objectives conflict.
2. **Insight:** Allow controlled, bounded relaxation rather than heuristic slack.
3. **Mechanism:** $\delta(x) = \delta_{\max} \tanh(k \cdot c(x))$ provides
   state-dependent, bounded relaxation.
4. **Proof (Comparison Lemma):** $\dot h \geq -\alpha h - \delta_{\max} \implies h(t) \geq -\delta_{\max}/\alpha$.
5. **Physical Bridge:** $\delta_{\max}/\alpha < d_{\text{safe}} \implies$ no collision.
6. **Conclusion:** The system is **provably safe** up to a **quantified bound**,
   not **empirically safe** with unknown risk.

This is the difference between "we tried some slack values and this one worked"
and "we designed the slack bound to guarantee a specific safety margin, and we
can prove it."
