"""Smoke tests for the proposed controller and scenarios."""

import numpy as np
import pytest

cvxpy = pytest.importorskip("cvxpy")

from controllers.adaptive_qp_wrapper import AdaptiveQPController
from dynamics.double_integrator_3d import DoubleIntegrator3D
from simulation.scenarios import SCENARIOS


@pytest.mark.parametrize("name", ["forced_relaxation", "dense_clutter"])
def test_scenario_returns_valid_geometry(name):
    obstacles, start, goal = SCENARIOS[name]()
    assert len(obstacles) > 0
    assert np.asarray(start).shape == (6,)
    assert np.asarray(goal).shape == (3,)
    for obstacle in obstacles:
        assert np.asarray(obstacle["pos"]).shape == (3,)
        assert obstacle["radius"] > 0


def test_controller_produces_finite_bounded_control():
    obstacles, start, goal = SCENARIOS["forced_relaxation"]()
    controller = AdaptiveQPController(
        goal=goal, delta_max=0.4, alpha1=2.0, alpha2=2.0,
        u_max=8.0, safe_margin=0.25, d_safe=0.25, d_collision=0.0,
    )
    dynamics = DoubleIntegrator3D()
    state = np.asarray(start, dtype=float)

    for _ in range(30):
        u, metrics = controller.compute_control(state, obstacles)
        assert u.shape == (3,)
        assert np.all(np.isfinite(u))
        assert np.max(np.abs(u)) <= 8.0 + 1e-6
        assert metrics["relaxed_safety_bound"] == pytest.approx(0.1)
        state = dynamics.discrete_step(state, u)


def test_controller_respects_relaxed_barrier_tube():
    """The barrier must stay within the certified tube during a short rollout."""
    obstacles, start, goal = SCENARIOS["forced_relaxation"]()
    controller = AdaptiveQPController(
        goal=goal, delta_max=0.4, alpha1=2.0, alpha2=2.0,
        u_max=8.0, safe_margin=0.25, d_safe=0.25, d_collision=0.0,
    )
    dynamics = DoubleIntegrator3D()
    state = np.asarray(start, dtype=float)
    epsilon = 0.1

    for _ in range(60):
        u, _ = controller.compute_control(state, obstacles)
        state = dynamics.discrete_step(state, u)
        h_min = min(
            np.sum((state[:3] - np.asarray(o["pos"])) ** 2)
            - (o["radius"] + 0.25) ** 2
            for o in obstacles
        )
        # Allow a small discrete-time margin; the continuous-time bound is h >= -epsilon.
        assert h_min >= -epsilon - 0.05
