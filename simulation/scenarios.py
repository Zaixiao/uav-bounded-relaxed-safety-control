"""
Pre-Built 3D Experiment Scenarios
===================================

Each function returns (obstacles, start, goal) configuring a specific
test case for the 3D UAV safety-critical control framework.

Scenario Design Principles
---------------------------
Scenarios are designed to expose specific failure modes of strict hard-CBF QP:
  1. INFEASIBILITY:  Overlapping CBF safe zones → no u satisfies all constraints
  2. DEADLOCK:       Narrow corridor where progress requires h<0 momentarily
  3. OSCILLATION:    Symmetric geometry → directional ambiguity → heading jitter
  4. TIMEOUT:        Complex multi-obstacle field → conservative stalling

Key design parameter: d_safe = 0.25 (in the controller).
Safe radius = obstacle_radius + d_safe.

Overlap condition: spacing < 2 * safe_radius
  → h < 0 at the midpoint → opposing CBF constraints → hard QP infeasible
"""

import numpy as np


# ==============================================================================
# Scenario 1: Forced Relaxation — Overlapping Safe Zones
# ==============================================================================

def scenario_forced_relaxation():
    """
    Gate obstacles at x=3.5 with overlapping safe zones force hard CBF into
    a detour around the gate edge. Relaxation enables direct center passage.

    Design:
      - Gate: 2 obstacles at x=3.5, y=+-0.96, r=0.75
        safe_r = 1.00, spacing = 1.92, overlap = 2*1.00 - 1.92 = 0.08 per pair
        At centerline (y=0): h = 0.96 - 1.00 = -0.04 for BOTH → QP infeasible
        h = -0.04 > -epsilon (-0.10) → relaxed CBF satisfied
      - Walls: 2 large obstacles at x=3.5, y=+-4.40, r=1.50
        safe_r = 1.75, creates feasible corridor y in [1.96, 2.65] (0.69m wide)
      - Ceiling/floor: 5 obstacles each at z=+-0.90, r=0.55, x in [1.5,5.5]
        safe_r = 0.80, prevents pure vertical bypass

    Expected BaselineQP (hard CBF):
      Detour through side corridor (|y| ~2.3). Path efficiency ~0.92-0.95.

    Expected FullMethod (relaxed):
      Direct passage through gate center. Path efficiency ~0.98-0.99.
    """
    obstacles = [
        # ── Gate: two obstacles at x=3.5, y=+-0.96 ──
        {"pos": np.array([3.5, 0.96, 0.0]), "radius": 0.75, "type": "sphere"},
        {"pos": np.array([3.5, -0.96, 0.0]), "radius": 0.75, "type": "sphere"},

        # ── Walls: large side obstacles at y=+-4.40 ──
        {"pos": np.array([3.5, 4.40, 0.0]), "radius": 1.50, "type": "sphere"},
        {"pos": np.array([3.5, -4.40, 0.0]), "radius": 1.50, "type": "sphere"},

        # ── Ceiling: 5 obstacles spanning x in [1.5, 5.5] at z=+0.90 ──
        {"pos": np.array([1.5, 0.0, 0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([2.5, 0.0, 0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([3.5, 0.0, 0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([4.5, 0.0, 0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([5.5, 0.0, 0.90]), "radius": 0.55, "type": "sphere"},

        # ── Floor: 5 obstacles at z=-0.90 ──
        {"pos": np.array([1.5, 0.0, -0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([2.5, 0.0, -0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([3.5, 0.0, -0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([4.5, 0.0, -0.90]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([5.5, 0.0, -0.90]), "radius": 0.55, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 2: Oscillation Trap — Symmetric Narrow Corridor
# ==============================================================================

def scenario_oscillation_trap():
    """
    A long narrow corridor formed by symmetric obstacle walls.

    Design:
      - Three pairs of obstacles at y = +-0.85, x = 2, 4, 6
      - r = 0.65 → safe_r = 0.90 > 0.85  → safe zones overlap along entire corridor
      - At centerline (y=0): h = 0.85 - 0.65 - 0.25 = -0.05 for BOTH walls
      - Continuous length forces SUSTAINED navigation through the infeasible region
      - Perfect symmetry → no preferred avoidance direction (left vs right)

    Expected BaselineQP (hard CBF):
      - If feasible:  HIGH heading variance (oscillates between walls)
      - More likely:  DEADLOCK — cannot maintain h>=0 and make progress

    Expected FullMethod (relaxed + circulation):
      - Lower heading variance (circulation breaks symmetry)
      - Navigates through with bounded relaxation
    """
    obstacles = []
    for x_pos in [2.0, 4.0, 6.0]:
        obstacles.append(
            {"pos": np.array([x_pos, 0.85, 0.0]), "radius": 0.65, "type": "sphere"})
        obstacles.append(
            {"pos": np.array([x_pos, -0.85, 0.0]), "radius": 0.65, "type": "sphere"})

    # Entry and exit guards to prevent bypass
    obstacles.append(
        {"pos": np.array([1.0, 0.0, 0.0]), "radius": 0.50, "type": "sphere"})
    obstacles.append(
        {"pos": np.array([7.0, 0.0, 0.0]), "radius": 0.50, "type": "sphere"})

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 3: Tight Slalom — Multi-Layer Near-Overlap
# ==============================================================================

def scenario_tight_slalom():
    """
    Multi-layer slalom with near-overlapping safe zones at each layer.

    Design:
      - Layer 1 (x=1.5): Central blocker r=1.2 → drone starts at h ~ -0.05
      - Layer 2 (x=3.0): Vertical slit at z=+-0.95, r=0.65 → h ~ -0.05 at center
      - Layer 3 (x=5.0): Horizontal slit at y=+-0.95, r=0.65 → h ~ -0.05 at center
      - Layer 4 (x=7.0): Final blocker r=0.9 near goal

    Each layer presents overlapping or near-overlapping safe zones.
    The alternating vertical/horizontal slits force 3D maneuvering.

    Expected BaselineQP (hard CBF):
      - INFEASIBLE at one of the slit layers
      - Or DEADLOCK if it manages to enter but cannot exit

    Expected FullMethod (relaxed):
      - Navigates through with sustained moderate delta(t)
      - Circulation helps orient through alternating slit directions
    """
    obstacles = [
        # Layer 1 (x=1.5): Large central blocker
        # r=1.2, safe_r=1.45. Start at x=0 → distance=1.5 → h = 1.5-1.2-0.25 = 0.05
        {"pos": np.array([1.5, 0.0, 0.0]), "radius": 1.20, "type": "sphere"},

        # Layer 2 (x=3.0): Vertical slit
        # spacing ±0.95, r=0.65 → safe_r=0.90 → overlap by ~0.05 at center
        {"pos": np.array([3.0, 0.0, 0.95]), "radius": 0.65, "type": "sphere"},
        {"pos": np.array([3.0, 0.0, -0.95]), "radius": 0.65, "type": "sphere"},

        # Layer 3 (x=5.0): Horizontal slit
        {"pos": np.array([5.0, 0.95, 0.0]), "radius": 0.65, "type": "sphere"},
        {"pos": np.array([5.0, -0.95, 0.0]), "radius": 0.65, "type": "sphere"},

        # Layer 4 (x=7.0): Final blocker
        {"pos": np.array([7.0, 0.0, 0.0]), "radius": 0.90, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 4: Dense Clutter — Many Obstacles, Overlapping Influence
# ==============================================================================

def scenario_dense_clutter():
    """
    High-density 3D obstacle field with overlapping CBF influence regions.

    Design:
      - 10 obstacles distributed in 3D volume along start-goal path
      - Obstacles positioned to create overlapping CBF constraint influence
      - Some safe zones overlap pairwise, creating local infeasibility pockets
      - The drone must find a feasible path through the maze

    Expected BaselineQP (hard CBF):
      - REDUCED SUCCESS RATE (~50-70%)
      - Failures from combined CBF constraint pressure at multiple boundaries

    Expected FullMethod (relaxed):
      - Higher success rate through controlled relaxation
      - Slightly longer path (safety-efficiency tradeoff)
    """
    obstacles = [
        # Near field — overlapping pairs
        {"pos": np.array([1.5, 0.6, 0.2]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([1.5, -0.6, -0.2]), "radius": 0.55, "type": "sphere"},

        # Mid field — central cluster with tight spacing
        {"pos": np.array([2.5, 0.3, 0.5]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([2.5, -0.5, -0.3]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([3.5, 0.0, 0.0]), "radius": 0.70, "type": "sphere"},

        # Far mid — another cluster
        {"pos": np.array([4.5, 0.7, -0.4]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([4.5, -0.6, 0.3]), "radius": 0.55, "type": "sphere"},
        {"pos": np.array([5.5, 0.2, 0.1]), "radius": 0.60, "type": "sphere"},

        # Near goal — final obstacle group
        {"pos": np.array([6.5, 0.5, 0.6]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([6.5, -0.4, -0.5]), "radius": 0.50, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 5: High Conflict — Goal Behind Obstacle
# ==============================================================================

def scenario_high_conflict():
    """
    Goal lies directly behind a large central obstacle with tighter side blockers.

    The CLF pulls the UAV straight toward the goal (through the obstacle),
    while the CBF pushes away. Tighter side obstacles reduce bypass options.

    Design (vs original):
      - Side obstacles moved closer (y=±1.8 instead of ±2.5)
      - Radius increased (r=1.0 instead of 0.8)
      - Creates a "pocket" that's harder to escape from

    Expected BaselineQP:
      - May still succeed but with longer path / lower efficiency
      - Potential deadlock if approach angle is unfavorable
    """
    obstacles = [
        {"pos": np.array([3.5, 0.0, 0.0]), "radius": 1.50, "type": "sphere"},
        # Tighter side obstacles — reduce bypass options
        {"pos": np.array([3.5, 1.8, 0.0]), "radius": 1.00, "type": "sphere"},
        {"pos": np.array([3.5, -1.8, 0.0]), "radius": 1.00, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 6: Narrow Passage — 3D Corridor
# ==============================================================================

def scenario_narrow_passage():
    """
    Two large obstacles with reduced gap create a narrow 3D corridor.

    Design (vs original):
      - Obstacles moved closer (y=±0.75 instead of ±1.0)
      - r=1.0, safe_r=1.25 → h = 0.75-1.0-0.25 = -0.50 at center
      - This is a TRUE narrow passage — hard CBF cannot maintain h>=0 through center

    Expected BaselineQP:
      - INFEASIBLE at the narrowest point
      - Or forced into a very wide detour (3D bypass over/under)

    Expected FullMethod:
      - Navigates through with bounded relaxation
      - May use vertical component (3D) to find feasible path
    """
    obstacles = [
        {"pos": np.array([3.0, 0.75, -0.2]), "radius": 1.00, "type": "sphere"},
        {"pos": np.array([3.0, -0.75, 0.2]), "radius": 1.00, "type": "sphere"},
        {"pos": np.array([5.0, 0.00, 0.5]), "radius": 0.80, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 7: Disturbance Rejection
# ==============================================================================

def scenario_disturbance():
    """
    Moderate obstacle field with cross-wind designed to push UAV
    toward obstacles, testing robustness of the safety guarantee.
    """
    obstacles = [
        {"pos": np.array([2.5, 1.2, 0.0]), "radius": 0.90, "type": "sphere"},
        {"pos": np.array([2.5, -1.2, 0.0]), "radius": 0.90, "type": "sphere"},
        {"pos": np.array([4.5, 0.5, 0.5]), "radius": 0.70, "type": "sphere"},
        {"pos": np.array([4.5, -0.5, -0.5]), "radius": 0.70, "type": "sphere"},
        {"pos": np.array([6.0, 0.0, 0.0]), "radius": 0.60, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 8: Head-On Collision Course (Legacy — kept for comparison)
# ==============================================================================

def scenario_head_on_collision():
    """
    Original multi-layer obstacle slalom with passable gaps.

    Kept for backward compatibility and as a "mild" baseline scenario.
    Compared against the new tight_slalom to show effect of spacing.
    """
    obstacles = [
        {"pos": np.array([1.5, 0.0, 0.0]), "radius": 1.00, "type": "sphere"},
        {"pos": np.array([3.0, 0.0, 1.2]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([3.0, 0.0, -1.2]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([5.0, 1.2, 0.0]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([5.0, -1.2, 0.0]), "radius": 0.50, "type": "sphere"},
        {"pos": np.array([7.0, 0.0, 0.0]), "radius": 0.60, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])

    return obstacles, start, goal


# ==============================================================================
# Scenario 9: Cluttered 3D Environment (Legacy — kept for comparison)
# ==============================================================================

def scenario_cluttered():
    """
    Original cluttered environment with moderate obstacle density.

    Kept for backward compatibility.
    The new dense_clutter scenario is the harder variant.
    """
    obstacles = [
        {"pos": np.array([2.0, 0.5, 0.0]), "radius": 0.70, "type": "sphere"},
        {"pos": np.array([2.5, -1.0, 1.0]), "radius": 0.80, "type": "sphere"},
        {"pos": np.array([4.0, 0.0, -0.5]), "radius": 1.00, "type": "sphere"},
        {"pos": np.array([4.5, 1.5, 0.8]), "radius": 0.60, "type": "sphere"},
        {"pos": np.array([3.0, -1.5, -0.3]), "radius": 0.70, "type": "sphere"},
        {"pos": np.array([5.5, 0.0, 0.5]), "radius": 0.90, "type": "sphere"},
    ]

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 0.0, 0.5])

    return obstacles, start, goal


# ==============================================================================
# Scenario Registry
# ==============================================================================

SCENARIOS = {
    # Primary scenarios (new — designed to expose hard-CBF failures)
    "forced_relaxation":   scenario_forced_relaxation,
    "oscillation_trap":    scenario_oscillation_trap,
    "tight_slalom":        scenario_tight_slalom,
    "dense_clutter":       scenario_dense_clutter,

    # Core scenarios (tightened from originals)
    "high_conflict":       scenario_high_conflict,
    "narrow_passage":      scenario_narrow_passage,

    # Auxiliary
    "disturbance":         scenario_disturbance,

    # Legacy (original designs, kept for comparison)
    "head_on_collision":   scenario_head_on_collision,
    "cluttered":           scenario_cluttered,
}


def get_scenario(name):
    """Get a scenario by name."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {list(SCENARIOS.keys())}")
    return SCENARIOS[name]()
