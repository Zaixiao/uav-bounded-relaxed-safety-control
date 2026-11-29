"""
Advanced Experiment Scenarios
===============================

Research-grade scenarios for comprehensive evaluation:

    1. Dynamic Obstacles — Moving spherical obstacles with crossing trajectories
    2. Multi-UAV — Multiple agents with inter-agent collision avoidance
    3. Maze — Narrow passages, cluttered, dead-end structures
    4. Density Ablation — Variable obstacle count for scaling analysis
    5. Robustness — Wind disturbance, sensor noise, model mismatch
"""

import numpy as np


# ==============================================================================
# 1. Dynamic Obstacles
# ==============================================================================

def scenario_dynamic_obstacles(n_obstacles=4):
    """
    Static + moving spherical obstacles with random velocities.

    Moving obstacles create time-varying conflict geometry that tests
    whether controllers can continuously adapt safety-performance trade-offs.
    """
    np.random.seed(42)
    obstacles = []

    # Static obstacles
    static = [
        {"pos": np.array([4.0, 0.0, 0.0]), "radius": 1.0, "dynamic": False},
        {"pos": np.array([6.0, 2.0, 0.5]), "radius": 0.7, "dynamic": False},
    ]

    # Moving obstacles — crossing paths
    dynamic = [
        {"pos": np.array([2.0, -2.0, 0.0]), "radius": 0.6, "dynamic": True,
         "velocity": np.array([0.12, 0.10, 0.02])},
        {"pos": np.array([2.0, 2.0, -0.5]), "radius": 0.6, "dynamic": True,
         "velocity": np.array([0.12, -0.08, 0.0])},
        {"pos": np.array([5.0, -1.5, 0.3]), "radius": 0.5, "dynamic": True,
         "velocity": np.array([-0.06, 0.04, 0.03])},
        {"pos": np.array([5.0, 1.5, -0.3]), "radius": 0.5, "dynamic": True,
         "velocity": np.array([-0.06, -0.04, -0.02])},
    ]

    obstacles = static + dynamic[:n_obstacles - len(static)]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# 2. Multi-UAV Scenario
# ==============================================================================

def scenario_multi_uav(n_agents=3):
    """
    Multi-agent collision avoidance scenario.

    Each agent has its own start, goal, and must avoid both static obstacles
    AND other agents (treated as dynamic spherical obstacles).

    Decentralized: each agent runs its own controller independently.
    Inter-agent safety is enforced via pairwise CBF constraints.
    """
    np.random.seed(123)

    # Shared static obstacles
    obstacles = [
        {"pos": np.array([4.0, 0.0, 1.0]), "radius": 1.2, "dynamic": False},
        {"pos": np.array([4.0, -2.5, -0.5]), "radius": 0.8, "dynamic": False},
        {"pos": np.array([6.0, 2.0, 0.0]), "radius": 0.9, "dynamic": False},
    ]

    # Agent configurations
    agents = []
    for i in range(n_agents):
        angle = 2 * np.pi * i / n_agents
        start_pos = np.array([0.5 * np.cos(angle), 0.5 * np.sin(angle), 0.0])
        goal_pos = np.array([7.0 + 0.5 * np.cos(angle + np.pi),
                             0.5 * np.sin(angle + np.pi), 0.0])
        agents.append({
            "id": i,
            "start": np.concatenate([start_pos, np.zeros(3)]),
            "goal": goal_pos,
            "radius": 0.3,  # agent body radius for inter-agent CBF
        })

    return obstacles, agents


# ==============================================================================
# 3. Maze Environment
# ==============================================================================

def scenario_maze():
    """
    Maze-like environment with narrow passages and dead-end structures.

    Designed to test:
        - APF local minima (dead-end traps attractive field)
        - QP feasibility in highly constrained regions
        - Conflict handling in multi-obstacle narrow corridors

    Layout (top-down view, Z=0):
        Walls formed by rows of spherical obstacles creating corridors.
    """
    obstacles = []
    r = 0.35  # obstacle radius

    # Corridor walls (grid of spheres forming walls)
    # Left wall
    for y in np.arange(-3, 3.5, 0.8):
        obstacles.append({"pos": np.array([2.0, y, 1.5]), "radius": r})
        obstacles.append({"pos": np.array([2.0, y, -1.5]), "radius": r})

    # Right wall
    for y in np.arange(-3, 3.5, 0.8):
        obstacles.append({"pos": np.array([5.5, y, 1.5]), "radius": r})
        obstacles.append({"pos": np.array([5.5, y, -1.5]), "radius": r})

    # Horizontal dividers (create maze structure)
    for x in np.arange(2.5, 5.5, 0.7):
        obstacles.append({"pos": np.array([x, 1.8, 0.0]), "radius": r})
        obstacles.append({"pos": np.array([x, -1.8, 0.0]), "radius": r})

    # Dead-end blocker
    for z in np.arange(-1.0, 1.5, 0.8):
        obstacles.append({"pos": np.array([3.8, 0.0, z]), "radius": r})

    # Narrow passage gap: intentionally leave one narrow opening
    # (no obstacle at [3.8, 0.8, 0.0] — this is the passage)

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([7.5, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# 4. Obstacle Density Ablation
# ==============================================================================

def scenario_density_ablation(n_obstacles=10):
    """
    Generate environments with variable obstacle density.

    Obstacles are randomly placed in the workspace (not overlapping
    start or goal). Higher density → more constrained → tests
    feasibility degradation and computation scaling.
    """
    np.random.seed(42)
    obstacles = []

    workspace_bounds = np.array([[1.0, 7.0], [-3.0, 3.0], [-2.0, 2.0]])
    start_pos = np.array([0.0, 0.0, 0.0])
    goal_pos = np.array([8.0, 0.0, 0.0])

    attempts = 0
    while len(obstacles) < n_obstacles and attempts < 500:
        pos = np.array([
            np.random.uniform(*workspace_bounds[0]),
            np.random.uniform(*workspace_bounds[1]),
            np.random.uniform(*workspace_bounds[2]),
        ])
        radius = np.random.uniform(0.3, 0.8)

        # Avoid placing obstacles too close to start or goal
        if np.linalg.norm(pos - start_pos) < 1.5:
            attempts += 1
            continue
        if np.linalg.norm(pos - goal_pos) < 1.5:
            attempts += 1
            continue

        # Avoid overlapping existing obstacles
        overlap = False
        for obs in obstacles:
            if np.linalg.norm(pos - obs["pos"]) < radius + obs["radius"] + 0.3:
                overlap = True
                break
        if overlap:
            attempts += 1
            continue

        obstacles.append({"pos": pos, "radius": radius})
        attempts += 1

    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([8.0, 0.0, 0.0])
    return obstacles, start, goal


# ==============================================================================
# 5. Robustness Under Uncertainty
# ==============================================================================

def scenario_robustness():
    """
    Scenario designed for robustness testing.

    Features:
        - Cross-wind pushing toward obstacles
        - Sensor noise on position and velocity
        - Moderate obstacle density
    """
    obstacles = [
        {"pos": np.array([3.0, 1.5, 0.0]), "radius": 0.8},
        {"pos": np.array([3.0, -1.5, 0.0]), "radius": 0.8},
        {"pos": np.array([5.0, 0.5, 0.8]), "radius": 0.7},
        {"pos": np.array([5.0, -0.5, -0.6]), "radius": 0.7},
        {"pos": np.array([7.0, 1.0, 0.0]), "radius": 0.6},
        {"pos": np.array([7.0, -1.0, 0.0]), "radius": 0.6},
    ]
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    goal = np.array([9.0, 0.0, 0.0])
    return obstacles, start, goal
