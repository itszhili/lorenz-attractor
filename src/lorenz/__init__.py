"""lorenz: simulate and visualize the Lorenz butterfly attractor."""

from .animate import animate_butterfly, render_animation
from .plot import plot_butterfly, plot_separation
from .simulate import TwinResult, simulate, simulate_twins
from .system import LorenzParams, integrate_rk4, lorenz_rhs

__version__ = "0.1.0"

__all__ = [
    "LorenzParams",
    "TwinResult",
    "animate_butterfly",
    "integrate_rk4",
    "lorenz_rhs",
    "plot_butterfly",
    "plot_separation",
    "render_animation",
    "simulate",
    "simulate_twins",
    "__version__",
]
