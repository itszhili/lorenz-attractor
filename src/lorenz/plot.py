"""Static matplotlib figures: the classic x-z butterfly view and diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from .simulate import TwinResult

__all__ = ["plot_butterfly", "plot_separation", "PRIMARY_COLOR", "TWIN_COLOR"]

PRIMARY_COLOR = "#16803C"
TWIN_COLOR = "#246BFE"
BACKGROUND = "#FFFFFF"


def plot_butterfly(result: TwinResult, linewidth: float = 1.5) -> Figure:
    """Plot both trajectories projected onto the classic x-z plane.

    This is the viewing angle of Lorenz's original 1963 paper, in which the
    two lobes of the attractor spread out like butterfly wings.
    """
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.plot(result.primary[:, 0], result.primary[:, 2], color=PRIMARY_COLOR,
            linewidth=linewidth, alpha=0.8, label="primary")
    ax.plot(result.twin[:, 0], result.twin[:, 2], color=TWIN_COLOR,
            linewidth=linewidth, alpha=0.8, label="twin (+1e-3)")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title(
        f"Lorenz attractor  (σ={result.params.sigma:g}, "
        f"ρ={result.params.rho:g}, β={result.params.beta:g})"
    )
    ax.legend(frameon=False, loc="upper right")
    ax.set_aspect("equal", adjustable="datalim")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def plot_separation(result: TwinResult) -> Figure:
    """Plot the distance between the twin trajectories on a log scale.

    The initially straight segment on the log axis is the fingerprint of
    exponential divergence; its slope estimates the largest Lyapunov exponent.
    """
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.semilogy(result.time, result.separation, color=PRIMARY_COLOR, linewidth=1.0)
    ax.set_xlabel("time")
    ax.set_ylabel("‖primary − twin‖")
    ax.set_title("Sensitive dependence on initial conditions")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 150) -> Path:
    """Save a figure to disk, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
