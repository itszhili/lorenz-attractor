"""Animated butterfly: two points with slightly different initial conditions
draw the attractor in the fixed x-z view, with fading trails.

This reproduces the interactive canvas demo: no camera rotation, just two
pens tracing the wings.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection

from .plot import PRIMARY_COLOR, TWIN_COLOR
from .simulate import TwinResult, simulate_twins

__all__ = ["animate_butterfly", "render_animation"]


def _fading_segments(points: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Build line segments and per-segment alphas for a fading trail."""
    tail = points[-max_len:]
    if len(tail) < 2:
        return np.empty((0, 2, 2)), np.empty(0)
    segments = np.stack([tail[:-1], tail[1:]], axis=1)
    alphas = np.linspace(0.05, 0.9, len(segments))
    return segments, alphas


def animate_butterfly(
    result: TwinResult | None = None,
    steps_per_frame: int = 25,
    trail_length: int = 4000,
    figsize: tuple[float, float] = (7.0, 6.0),
    dpi: int = 100,
    interval: int = 60,
) -> tuple[plt.Figure, FuncAnimation]:
    """Create the two-pen butterfly animation.

    Args:
        result: Precomputed twin trajectories. Simulated on the fly if None.
        steps_per_frame: How many integration steps advance per frame.
        trail_length: Number of recent points kept visible per trajectory.
        figsize: Figure size in inches.
        dpi: Figure resolution.
        interval: Delay between frames in milliseconds.

    Returns:
        The figure and the :class:`~matplotlib.animation.FuncAnimation`.
        Keep a reference to the animation object, or it will be garbage
        collected and the animation will stop.
    """
    if result is None:
        result = simulate_twins()

    xz1 = result.primary[:, [0, 2]]
    xz2 = result.twin[:, [0, 2]]
    n_frames = max(1, (len(xz1) - 1) // steps_per_frame)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    pad = 2.0
    ax.set_xlim(xz1[:, 0].min() - pad, xz1[:, 0].max() + pad)
    ax.set_ylim(xz1[:, 1].min() - pad, xz1[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    trail1 = LineCollection([], colors=PRIMARY_COLOR, linewidths=1.65, capstyle="round")
    trail2 = LineCollection([], colors=TWIN_COLOR, linewidths=1.65, capstyle="round")
    ax.add_collection(trail1)
    ax.add_collection(trail2)
    head1, = ax.plot([], [], "o", color=PRIMARY_COLOR, markersize=5)
    head2, = ax.plot([], [], "o", color=TWIN_COLOR, markersize=5)
    fig.tight_layout(pad=0.5)

    def update(frame: int):
        end = min((frame + 1) * steps_per_frame + 1, len(xz1))
        for pts, trail, head in ((xz1[:end], trail1, head1), (xz2[:end], trail2, head2)):
            segments, alphas = _fading_segments(pts, trail_length)
            trail.set_segments(segments)
            trail.set_alpha(None)
            base = trail.get_edgecolor()[:1] if len(segments) else np.empty((0, 4))
            if len(segments):
                colors = np.repeat(base, len(segments), axis=0)
                colors[:, 3] = alphas
                trail.set_color(colors)
            head.set_data([pts[-1, 0]], [pts[-1, 1]])
        return trail1, trail2, head1, head2

    animation = FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=True)
    return fig, animation


def render_animation(
    output: str | Path,
    fps: int = 30,
    **kwargs,
) -> Path:
    """Render the butterfly animation to a GIF or MP4 file.

    The writer is chosen from the file extension: ``.gif`` uses Pillow,
    ``.mp4`` uses ffmpeg (which must be installed and on PATH).

    Args:
        output: Destination path ending in ``.gif`` or ``.mp4``.
        fps: Frames per second of the rendered file.
        **kwargs: Forwarded to :func:`animate_butterfly`.

    Returns:
        The path of the written file.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    suffix = output.suffix.lower()
    if suffix == ".gif":
        writer = PillowWriter(fps=fps)
    elif suffix == ".mp4":
        writer = FFMpegWriter(fps=fps, bitrate=1800)
    else:
        raise ValueError(f"Unsupported output format {suffix!r}; use .gif or .mp4")

    fig, animation = animate_butterfly(**kwargs)
    try:
        animation.save(output, writer=writer)
    finally:
        plt.close(fig)
    return output
