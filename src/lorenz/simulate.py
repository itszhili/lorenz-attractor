"""High-level simulation helpers, including the twin-trajectory experiment."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .system import LorenzParams, integrate_rk4

__all__ = ["TwinResult", "simulate", "simulate_twins"]

Vector = NDArray[np.float64]

DEFAULT_INITIAL_STATE = (1.0, 1.0, 1.0)
DEFAULT_PERTURBATION = 1e-3


def simulate(
    initial_state: tuple[float, float, float] = DEFAULT_INITIAL_STATE,
    params: LorenzParams | None = None,
    dt: float = 0.005,
    n_steps: int = 10_000,
) -> Vector:
    """Integrate a single trajectory of the Lorenz system.

    Returns:
        Array of shape ``(n_steps + 1, 3)``.
    """
    params = params or LorenzParams()
    return integrate_rk4(np.asarray(initial_state), params, dt=dt, n_steps=n_steps)


@dataclass(frozen=True, slots=True)
class TwinResult:
    """Result of a twin-trajectory (butterfly effect) experiment.

    Attributes:
        time: Time axis, shape ``(n_steps + 1,)``.
        primary: Reference trajectory, shape ``(n_steps + 1, 3)``.
        twin: Perturbed trajectory, shape ``(n_steps + 1, 3)``.
        params: Parameters used for the integration.
    """

    time: Vector
    primary: Vector
    twin: Vector
    params: LorenzParams = field(default_factory=LorenzParams)

    @property
    def separation(self) -> Vector:
        """Euclidean distance between the two trajectories over time."""
        return np.linalg.norm(self.primary - self.twin, axis=-1)


def simulate_twins(
    initial_state: tuple[float, float, float] = DEFAULT_INITIAL_STATE,
    perturbation: float = DEFAULT_PERTURBATION,
    params: LorenzParams | None = None,
    dt: float = 0.005,
    n_steps: int = 10_000,
) -> TwinResult:
    """Integrate two trajectories whose initial conditions differ slightly.

    The twin starts at ``initial_state + (perturbation, 0, 0)``. For chaotic
    parameters the separation grows roughly exponentially until it saturates
    at the diameter of the attractor -- the butterfly effect.

    Args:
        initial_state: Initial condition of the reference trajectory.
        perturbation: Offset added to the x-coordinate of the twin.
        params: System parameters (classic chaotic values by default).
        dt: Integration time step.
        n_steps: Number of integration steps.

    Returns:
        A :class:`TwinResult` bundling both trajectories.
    """
    params = params or LorenzParams()
    starts = np.array(
        [
            initial_state,
            (initial_state[0] + perturbation, initial_state[1], initial_state[2]),
        ]
    )
    batch = integrate_rk4(starts, params, dt=dt, n_steps=n_steps)
    time = np.arange(n_steps + 1, dtype=np.float64) * dt
    return TwinResult(time=time, primary=batch[:, 0, :], twin=batch[:, 1, :], params=params)
