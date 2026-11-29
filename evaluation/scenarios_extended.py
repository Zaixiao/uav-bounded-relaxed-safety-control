"""
Extended Experiment Scenarios
================================

Five research-grade scenarios for comprehensive comparative evaluation:

    1. low_conflict:    Simple navigation, tests convergence efficiency
    2. high_conflict:   Goal behind large obstacle, stress-tests coordination
    3. narrow_passage:  Tight corridor, tests APF local-minima and MPC burden
    4. dynamic_obstacle: Moving obstacle, tests online adaptability
    5. disturbance:     Wind + noise, tests robustness
"""

import numpy as np


# ==============================================================================
# Scenario 1: Low-Conflict
# ==============================================================================

def scenario_low_conflict():
    """
    Sparse obstacles with clear path to goal.
    Tests: convergence efficiency, unnecessary relaxation avoidance.

    In low-conflict, our method should use δ ≈ 0 and λ ≈ p_base,
    behaving similarly to standard CBF-QP but with theoretical guarantees.
    """
    obstacles = [
        {"pos": np.array([3.0, 2.5, 0.0]), "radius": 0.8, "type": "sphere"},
        {"pos": np.array([5.0, -2.0, 1.0]), "radius": 0.7, "type": "sphere"},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 2: High-Conflict (Goal Behind Large Obstacle)
# ==============================================================================

def scenario_high_conflict():
    """
    Goal lies directly behind a large central obstacle with side blockers.
    Tests: feasibility handling, adaptive coordination, safety preservation.

    This is the PRIMARY stress-test for conflict-aware methods.
    Expected: c ≈ 2 for much of the trajectory, δ → δ_max, λ → small.
    """
    obstacles = [
        {"pos": np.array([3.5, 0.0, 0.0]), "radius": 1.6, "type": "sphere"},
        {"pos": np.array([3.5, 3.0, 0.0]), "radius": 0.9, "type": "sphere"},
        {"pos": np.array([3.5, -3.0, 0.0]), "radius": 0.9, "type": "sphere"},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 3: Narrow Passage
# ==============================================================================

def scenario_narrow_passage():
    """
    Two large obstacles create a tight 3D corridor.
    Tests: APF local-minima, MPC computational burden, our method's stability.

    The narrow gap (≈1.0m between 1.0m-radius obstacles) forces precise
    navigation. APF typically fails here due to repulsive field cancellation.
    """
    obstacles = [
        {"pos": np.array([3.5, 1.2, 0.0]), "radius": 1.1, "type": "sphere"},
        {"pos": np.array([3.5, -1.2, 0.0]), "radius": 1.1, "type": "sphere"},
        {"pos": np.array([5.5, 0.0, 0.8]), "radius": 0.8, "type": "sphere"},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 4: Dynamic Obstacle
# ==============================================================================

def scenario_dynamic_obstacle():
    """
    One static obstacle + one moving obstacle that crosses the UAV's path.
    Tests: online adaptability, real-time safety handling.

    The moving obstacle creates time-varying conflict that requires
    continuous re-evaluation of the safety-performance trade-off.
    """
    obstacles = [
        {"pos": np.array([4.0, 0.0, 0.0]), "radius": 1.2, "type": "sphere",
         "dynamic": False},
        {"pos": np.array([2.0, -2.0, 0.0]), "radius": 0.7, "type": "sphere",
         "dynamic": True, "velocity": np.array([0.15, 0.08, 0.0])},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 1.0, 0.5])
    return obstacles, start, goal


# ==============================================================================
# Scenario 5: Disturbance Robustness
# ==============================================================================

def scenario_disturbance():
    """
    Moderate obstacle field with wind designed to push UAV toward obstacles.
    Tests: robustness, recovery under external perturbations.

    Cross-wind of 1.5 m/s in +Y direction pushes UAV toward obstacles
    on that side, testing whether safety guarantees hold under disturbance.
    """
    obstacles = [
        {"pos": np.array([2.5, 1.5, 0.0]), "radius": 0.8, "type": "sphere"},
        {"pos": np.array([2.5, -1.5, 0.0]), "radius": 0.8, "type": "sphere"},
        {"pos": np.array([4.5, 0.8, 0.5]), "radius": 0.7, "type": "sphere"},
        {"pos": np.array([4.5, -0.8, -0.3]), "radius": 0.7, "type": "sphere"},
        {"pos": np.array([6.5, 0.0, 0.0]), "radius": 0.9, "type": "sphere"},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.5, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 6: Head-On Dynamic Obstacle
# ==============================================================================

def scenario_head_on():
    """
    A large obstacle moves directly toward the UAV's path.

    This creates EXTREME time-varying conflict as the obstacle approaches.
    The controller must detect the emerging collision and reroute in real-time.
    Tests: worst-case dynamic conflict resolution.
    """
    obstacles = [
        {"pos": np.array([3.5, 0.0, 0.0]), "radius": 1.0, "type": "sphere",
         "dynamic": True, "velocity": np.array([-0.08, 0.02, 0.0])},
        {"pos": np.array([5.0, -1.0, 0.0]), "radius": 0.7, "type": "sphere",
         "dynamic": False},
        {"pos": np.array([6.0, 1.2, 0.3]), "radius": 0.6, "type": "sphere",
         "dynamic": False},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 7: Dynamic Obstacle Swarm
# ==============================================================================

def scenario_dynamic_swarm():
    """
    Multiple moving obstacles with crossing trajectories.

    Creates a highly dynamic environment where the UAV must continuously
    replan to avoid multiple simultaneously moving threats.
    Tests: multi-threat dynamic conflict handling.
    """
    obstacles = [
        {"pos": np.array([3.0, 0.0, 0.0]), "radius": 1.0, "type": "sphere",
         "dynamic": False},
        {"pos": np.array([2.0, -2.5, 0.0]), "radius": 0.6, "type": "sphere",
         "dynamic": True, "velocity": np.array([0.10, 0.08, 0.02])},
        {"pos": np.array([2.0, 2.5, 0.0]), "radius": 0.6, "type": "sphere",
         "dynamic": True, "velocity": np.array([0.10, -0.07, 0.0])},
        {"pos": np.array([5.0, -2.0, 0.5]), "radius": 0.5, "type": "sphere",
         "dynamic": True, "velocity": np.array([-0.05, 0.06, 0.02])},
        {"pos": np.array([5.0, 2.0, -0.5]), "radius": 0.5, "type": "sphere",
         "dynamic": True, "velocity": np.array([-0.05, -0.05, -0.02])},
        {"pos": np.array([7.0, 0.0, 0.0]), "radius": 0.7, "type": "sphere",
         "dynamic": False},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([9.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 8: Multi-UAV Crossing
# ==============================================================================

def scenario_multi_uav_crossing():
    """
    Simulates other UAVs as obstacles with intersecting paths.

    Multiple "other agents" (modeled as dynamic spherical obstacles)
    cross the ego-UAV's path from different directions, creating
    complex inter-agent conflict patterns.
    Tests: decentralized multi-agent safety.
    """
    obstacles = [
        # Other UAV 1: crossing from left to right
        {"pos": np.array([3.5, 2.0, 0.0]), "radius": 0.4, "type": "agent",
         "dynamic": True, "velocity": np.array([0.05, -0.06, 0.0])},
        # Other UAV 2: crossing from right to left (opposite)
        {"pos": np.array([5.0, -2.0, 0.0]), "radius": 0.4, "type": "agent",
         "dynamic": True, "velocity": np.array([-0.04, 0.07, 0.01])},
        # Other UAV 3: moving parallel but offset
        {"pos": np.array([1.5, 1.0, -0.3]), "radius": 0.4, "type": "agent",
         "dynamic": True, "velocity": np.array([0.08, 0.0, 0.01])},
        # Static obstacle as central hazard
        {"pos": np.array([4.0, 0.0, 0.0]), "radius": 0.9, "type": "sphere",
         "dynamic": False},
        {"pos": np.array([6.5, 0.5, 0.5]), "radius": 0.5, "type": "sphere",
         "dynamic": False},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Scenario 9: Dense Cluster (Extreme Stress-Test)
# ==============================================================================

def scenario_dense_cluster():
    """
    Very dense obstacle cluster directly between start and goal.

    The UAV must navigate through or around a tight formation of obstacles.
    This is an EXTREME stress-test that pushes all controllers to their limits.
    Tests: worst-case feasibility and safety.
    """
    obstacles = []
    # Central dense cluster: 3x3x2 grid in a tight space
    for i in range(3):
        for j in range(3):
            for k in range(2):
                x = 3.5 + i * 1.0
                y = -1.0 + j * 1.0
                z = -0.5 + k * 1.0
                # Skip center to create a narrow passage
                if i == 1 and j == 1:
                    continue
                obstacles.append({
                    "pos": np.array([x, y, z]),
                    "radius": 0.4,
                    "type": "sphere",
                    "dynamic": False,
                })

    # Side blockers
    obstacles.append({"pos": np.array([3.5, -2.5, 0.0]), "radius": 0.8, "type": "sphere"})
    obstacles.append({"pos": np.array([3.5, 2.5, 0.0]), "radius": 0.8, "type": "sphere"})
    obstacles.append({"pos": np.array([6.5, 0.0, 0.0]), "radius": 0.7, "type": "sphere"})

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# Registry
# ==============================================================================

SCENARIOS_EXTENDED = {
    "low_conflict": ("Low-Conflict Navigation", scenario_low_conflict, False, False),
    "high_conflict": ("High-Conflict (Goal Behind Obstacle)", scenario_high_conflict, False, False),
    "narrow_passage": ("Narrow Passage", scenario_narrow_passage, False, False),
    "dynamic_obstacle": ("Dynamic Obstacle", scenario_dynamic_obstacle, True, False),
    "disturbance": ("Disturbance Robustness", scenario_disturbance, False, True),
    "head_on": ("Head-On Dynamic Obstacle", scenario_head_on, True, False),
    "dynamic_swarm": ("Dynamic Obstacle Swarm", scenario_dynamic_swarm, True, False),
    "multi_uav": ("Multi-UAV Crossing", scenario_multi_uav_crossing, True, False),
    "dense_cluster": ("Dense Cluster (Extreme)", scenario_dense_cluster, False, False),
}
# (display_name, scenario_fn, has_dynamic, has_wind)


def get_extended_scenario(name):
    """Get extended scenario by name."""
    if name not in SCENARIOS_EXTENDED:
        raise ValueError(f"Unknown scenario '{name}'. "
                         f"Available: {list(SCENARIOS_EXTENDED.keys())}")
    display_name, fn, has_dyn, has_wind = SCENARIOS_EXTENDED[name]
    obstacles, start, goal = fn()
    return obstacles, start, goal, display_name, has_dyn, has_wind
