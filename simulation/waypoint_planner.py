"""
Simple Waypoint Planner for Obstacle-Aware Navigation
======================================================

Generates intermediate waypoints to route around obstacles that block
the direct line-of-sight path from start to goal. Used by MPC and other
planning-based controllers to provide a feasible initial path.

Algorithm:
    1. Check if any obstacle intersects the line segment start→goal
    2. If blocked, generate lateral/vertical offset waypoints around the
       blocking obstacle(s)
    3. Return a waypoint sequence that navigates around obstacles
"""

import numpy as np


def line_obstacle_intersection(p_start, p_goal, obs_pos, obs_radius):
    """
    Check if a line segment intersects a sphere.

    Returns
    -------
    intersects : bool
    t : float or None
        Parameter along the line (0 to 1) of closest approach to obstacle center.
    dist : float
        Minimum distance from line segment to obstacle center.
    """
    d = p_goal - p_start
    d_norm_sq = np.dot(d, d)
    if d_norm_sq < 1e-10:
        return np.linalg.norm(p_start - obs_pos) < obs_radius, 0.0, \
               np.linalg.norm(p_start - obs_pos)

    t = np.clip(np.dot(obs_pos - p_start, d) / d_norm_sq, 0.0, 1.0)
    closest = p_start + t * d
    dist = np.linalg.norm(closest - obs_pos)
    return dist < obs_radius, t, dist


def generate_waypoints(start_pos, goal_pos, obstacles, safe_margin=0.3,
                       num_attempts=8):
    """
    Generate waypoints that avoid obstacles between start and goal.

    If the direct path is clear, returns only [goal_pos].
    If blocked, generates offset waypoints in lateral and vertical directions
    to route around obstacles.

    Parameters
    ----------
    start_pos : np.ndarray, shape (3,)
    goal_pos : np.ndarray, shape (3,)
    obstacles : list of dict
        Each with 'pos' (3,) and 'radius' (float).
    safe_margin : float
        Additional clearance beyond obstacle radius.
    num_attempts : int
        Number of offset directions to try.

    Returns
    -------
    waypoints : list of np.ndarray
        Intermediate waypoints (including goal as last point).
    """
    waypoints = [goal_pos]

    # Check if direct path is clear
    blocked = False
    for obs in obstacles:
        obs_pos = np.asarray(obs["pos"], dtype=float)
        obs_r = obs.get("radius", 0.5) + safe_margin
        intersects, _, _ = line_obstacle_intersection(
            start_pos, goal_pos, obs_pos, obs_r)
        if intersects:
            blocked = True
            break

    if not blocked:
        return waypoints

    # Find the most blocking obstacle (closest to line midpoint)
    mid = (start_pos + goal_pos) / 2.0
    blocking_obs = None
    min_dist = float("inf")
    for obs in obstacles:
        obs_pos = np.asarray(obs["pos"], dtype=float)
        obs_r = obs.get("radius", 0.5) + safe_margin
        _, _, dist = line_obstacle_intersection(start_pos, goal_pos, obs_pos, obs_r)
        if dist < obs_r and dist < min_dist:
            min_dist = dist
            blocking_obs = (obs_pos, obs_r)

    if blocking_obs is None:
        return waypoints

    obs_pos, obs_r = blocking_obs

    # Try offset directions to find a clear intermediate point
    # Directions: ±y, ±z, and combinations
    directions = []
    for axis in [1, 2]:  # y and z axes
        for sign in [1.0, -1.0]:
            d = np.zeros(3)
            d[axis] = sign
            directions.append(d)
    # Add diagonal directions (±y+z, ±y-z)
    for sy in [1.0, -1.0]:
        for sz in [1.0, -1.0]:
            d = np.array([0.0, sy, sz])
            directions.append(d / np.linalg.norm(d))

    best_waypoint = None
    best_path_length = float("inf")

    for d in directions[:num_attempts]:
        # Place waypoint at obstacle position + offset in direction d
        offset = d * (obs_r + safe_margin + 0.5)  # 0.5m extra clearance
        wp = obs_pos + offset

        # Check if this waypoint has clear line-of-sight from start AND to goal
        start_clear = True
        goal_clear = True
        for obs in obstacles:
            o_pos = np.asarray(obs["pos"], dtype=float)
            o_r = obs.get("radius", 0.5) + safe_margin
            if line_obstacle_intersection(start_pos, wp, o_pos, o_r)[0]:
                start_clear = False
                break
            if line_obstacle_intersection(wp, goal_pos, o_pos, o_r)[0]:
                goal_clear = False
                break

        if start_clear and goal_clear:
            path_length = (np.linalg.norm(wp - start_pos) +
                          np.linalg.norm(goal_pos - wp))
            if path_length < best_path_length:
                best_path_length = path_length
                best_waypoint = wp

    if best_waypoint is not None:
        return [best_waypoint, goal_pos]

    # Fallback: just go high above everything
    max_r = max(obs.get("radius", 0.5) + safe_margin for obs in obstacles)
    max_y = max(abs(np.asarray(obs["pos"], dtype=float)[1]) + obs.get("radius", 0.5)
                for obs in obstacles)
    fallback = np.array([mid[0], 0.0, max_r + 2.0])
    return [fallback, goal_pos]


def get_current_target(pos, waypoints, reached_threshold=0.5):
    """
    Get the current target waypoint.
    Advances to next waypoint when current is reached.

    Returns
    -------
    target : np.ndarray, shape (3,)
    remaining : list of np.ndarray
    """
    while len(waypoints) > 0:
        target = waypoints[0]
        if np.linalg.norm(pos - target) < reached_threshold:
            waypoints = waypoints[1:]
        else:
            return target, waypoints
    return None, []
