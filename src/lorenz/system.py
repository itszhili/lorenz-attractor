"""Lorenz system definition and numerical integration.

The Lorenz system is the three-dimensional ODE

    dx/dt = sigma * (y - x)
    dy/dt = x * (rho - z) - y
    dz/dt = x * y - beta * z

introduced by Edward Lorenz (1963) as a truncated model of atmospheric
convection. For the classic parameters ``sigma=10, rho=28, beta=8/3`` the
system is chaotic and its trajectories trace the famous butterfly-shaped
strange attractor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["LorenzParams", "lorenz_rhs", "integrate_rk4"]

Vector = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LorenzParams:
    """Parameters of the Lorenz system.

    Attributes:
        sigma: Prandtl number. Classic value is 10.
        rho: Rayleigh number. Classic (chaotic) value is 28.
        beta: Geometric factor. Classic value is 8/3.
    """

    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0

    def __post_init__(self) -> None:
        for name in ("sigma", "rho", "beta"):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")

    @property
    def fixed_points(self) -> tuple[Vector, ...]:
        """Analytical fixed points of the system.

        The origin is always a fixed point. For ``rho > 1`` two additional
        symmetric fixed points C+ and C- exist at the centres of the
        butterfly's wings.
        """
        origin = np.zeros(3)
        if self.rho <= 1.0:
            return (origin,)
        r = np.sqrt(self.beta * (self.rho - 1.0))
        c_plus = np.array([r, r, self.rho - 1.0])
        c_minus = np.array([-r, -r, self.rho - 1.0])
        return (origin, c_plus, c_minus)


def lorenz_rhs(state: Vector, params: LorenzParams) -> Vector:
    """Right-hand side of the Lorenz ODE.

    Args:
        state: State vector ``[x, y, z]`` (shape ``(3,)``) or a batch of
            states with shape ``(n, 3)``.
        params: System parameters.

    Returns:
        Time derivative with the same shape as ``state``.
    """
    state = np.asarray(state, dtype=np.float64)
    x, y, z = state[..., 0], state[..., 1], state[..., 2]
    return np.stack(
        [
            params.sigma * (y - x),
            x * (params.rho - z) - y,
            x * y - params.beta * z,
        ],
        axis=-1,
    )


def integrate_rk4(
    initial_state: Vector,
    params: LorenzParams,
    dt: float = 0.005,
    n_steps: int = 10_000,
) -> Vector:
    """Integrate the Lorenz system with the classic fourth-order Runge-Kutta.

    RK4 is accurate enough at small step sizes that the attractor's geometry
    is not visibly distorted by numerical error, unlike forward Euler.

    Args:
        initial_state: Initial condition ``[x0, y0, z0]``. May also be a
            batch of initial conditions with shape ``(n, 3)``, in which case
            all trajectories are integrated in parallel.
        params: System parameters.
        dt: Integration time step. Must be positive.
        n_steps: Number of integration steps. Must be positive.

    Returns:
        Trajectory array of shape ``(n_steps + 1, 3)`` for a single initial
        condition, or ``(n_steps + 1, n, 3)`` for a batch. The first entry is
        the initial state.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")

    state = np.asarray(initial_state, dtype=np.float64)
    if state.shape[-1] != 3:
        raise ValueError(f"state must have trailing dimension 3, got shape {state.shape}")

    trajectory = np.empty((n_steps + 1, *state.shape), dtype=np.float64)
    trajectory[0] = state

    half = dt / 2.0
    for i in range(n_steps):
        k1 = lorenz_rhs(state, params)
        k2 = lorenz_rhs(state + half * k1, params)
        k3 = lorenz_rhs(state + half * k2, params)
        k4 = lorenz_rhs(state + dt * k3, params)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        trajectory[i + 1] = state

    return trajectory
