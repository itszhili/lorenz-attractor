"""Command-line interface.

Examples:
    lorenz plot -o butterfly.png
    lorenz animate -o assets/lorenz.gif --steps 9000
    lorenz separation -o separation.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .animate import render_animation
from .plot import plot_butterfly, plot_separation, save_figure
from .simulate import simulate_twins
from .system import LorenzParams


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sigma", type=float, default=10.0, help="Prandtl number (default: 10)")
    parser.add_argument("--rho", type=float, default=28.0, help="Rayleigh number (default: 28)")
    parser.add_argument(
        "--beta", type=float, default=8.0 / 3.0, help="Geometric factor (default: 8/3)"
    )
    parser.add_argument("--dt", type=float, default=0.005, help="Integration step (default: 0.005)")
    parser.add_argument(
        "--steps", type=int, default=12_000, help="Number of steps (default: 12000)"
    )
    parser.add_argument(
        "--perturbation", type=float, default=1e-3,
        help="Initial offset of the twin trajectory (default: 1e-3)",
    )
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output file path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lorenz", description="Lorenz butterfly visualizations")
    sub = parser.add_subparsers(dest="command", required=True)

    plot = sub.add_parser("plot", help="Static butterfly figure (PNG/SVG/PDF)")
    _add_common_args(plot)

    sep = sub.add_parser("separation", help="Twin-trajectory divergence figure")
    _add_common_args(sep)

    anim = sub.add_parser("animate", help="Animated butterfly (GIF/MP4)")
    _add_common_args(anim)
    anim.add_argument("--fps", type=int, default=15, help="Frames per second (default: 15)")
    anim.add_argument(
        "--steps-per-frame", type=int, default=25,
        help="Integration steps advanced per frame (default: 25)",
    )
    anim.add_argument(
        "--trail", type=int, default=4000,
        help="Trail length in points (default: 4000)",
    )
    anim.add_argument("--dpi", type=int, default=100, help="Figure DPI (default: 100)")
    anim.add_argument(
        "--interval", type=int, default=60,
        help="Delay between frames in milliseconds (default: 60)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    params = LorenzParams(sigma=args.sigma, rho=args.rho, beta=args.beta)
    result = simulate_twins(
        perturbation=args.perturbation, params=params, dt=args.dt, n_steps=args.steps
    )

    if args.command == "plot":
        path = save_figure(plot_butterfly(result), args.output)
    elif args.command == "separation":
        path = save_figure(plot_separation(result), args.output)
    else:
        path = render_animation(
            args.output,
            fps=args.fps,
            result=result,
            steps_per_frame=args.steps_per_frame,
            trail_length=args.trail,
            dpi=args.dpi,
            interval=args.interval,
        )

    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
