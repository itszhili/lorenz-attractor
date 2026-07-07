# lorenz-attractor

<p align="center">
  <img src="assets/lorenz.gif" alt="Two trajectories of the Lorenz system, starting 0.001 apart, drawing the butterfly attractor" width="560">
</p>

<p align="center">
  <a href="https://github.com/yourname/lorenz-attractor/actions"><img src="https://img.shields.io/badge/CI-passing-brightgreen" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license"></a>
</p>

Simulate and animate the **Lorenz butterfly attractor** — two points whose initial
conditions differ by just `0.001` trace the wings of the attractor and rapidly
diverge, the textbook demonstration of chaos and the butterfly effect.

The Lorenz system (Lorenz, 1963):

```math
\dot{x} = \sigma (y - x), \qquad
\dot{y} = x (\rho - z) - y, \qquad
\dot{z} = x y - \beta z
```

Trajectories are integrated with a classic fourth-order Runge–Kutta scheme,
accurate enough that the attractor's geometry is not distorted by numerical
error. The animation uses the fixed *x–z* projection from Lorenz's original
paper — the view in which the two lobes spread out like butterfly wings.

## Features

- Clean, typed, dependency-light core (`numpy` + `matplotlib` only)
- Vectorized RK4 integrator with batch support (integrate many trajectories at once)
- Twin-trajectory experiment with separation diagnostics (butterfly effect)
- Animated GIF/MP4 export with fading trails, plus static figures
- CLI, tested (`pytest`), linted (`ruff`), CI-ready (GitHub Actions)

## Installation

```bash
git clone https://github.com/yourname/lorenz-attractor.git
cd lorenz-attractor
pip install -e ".[dev]"
```

Requires Python ≥ 3.10. MP4 export additionally requires `ffmpeg` on your `PATH`.

## Quick start

### Command line

```bash
# Animated butterfly (the GIF at the top of this README)
lorenz animate -o assets/lorenz.gif --steps 9000

# Static figure of the attractor
lorenz plot -o butterfly.png

# Divergence of the twin trajectories on a log scale
lorenz separation -o separation.png

# Explore other regimes: rho < 24.74 spirals into a fixed point
lorenz plot -o calm.png --rho 15
```

### Python API

```python
from lorenz import LorenzParams, simulate_twins, plot_butterfly
from lorenz.animate import render_animation

result = simulate_twins(perturbation=1e-3, n_steps=10_000)
print(f"Final separation: {result.separation[-1]:.2f}")

plot_butterfly(result).savefig("butterfly.png", dpi=150)
render_animation("lorenz.gif", result=result)
```

## Project structure

```
lorenz-attractor/
├── src/lorenz/
│   ├── system.py      # ODE definition, fixed points, RK4 integrator
│   ├── simulate.py    # Twin-trajectory experiment, separation metrics
│   ├── plot.py        # Static butterfly and divergence figures
│   ├── animate.py     # Fading-trail animation, GIF/MP4 export
│   └── cli.py         # `lorenz` command-line interface
├── tests/             # Physics-aware unit tests (RK4 order, fixed points, chaos)
├── assets/            # Rendered media used by this README
└── .github/workflows/ # CI: ruff + pytest on Python 3.10–3.12
```

## The physics in 30 seconds

For the classic parameters (σ = 10, ρ = 28, β = 8/3) the system is chaotic:
nearby trajectories separate exponentially at a rate given by the largest
Lyapunov exponent (≈ 0.9), yet every trajectory stays confined to the same
bounded, zero-volume *strange attractor*. Each point circles one wing an
unpredictable number of times before jumping to the other — the sequence of
left/right loops is itself chaotic. Below ρ ≈ 24.74 the chaos disappears and
trajectories spiral into one of two fixed points at the centres of the wings.

## Regenerating the README animation

```bash
lorenz animate -o /tmp/lorenz.mp4 --steps 9000
ffmpeg -i /tmp/lorenz.mp4 \
  -vf "fps=15,scale=520:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" \
  assets/lorenz.gif
```

The two-step render (MP4 → palette-optimized GIF) keeps the file around 1.5 MB;
a direct GIF export is roughly six times larger.

## Testing

```bash
pytest --cov=lorenz
ruff check src tests
```

The test suite verifies real physics, not just shapes: RK4's fourth-order
convergence, that analytical fixed points stay fixed under integration,
exponential divergence in the chaotic regime, and collapse to the origin
when ρ < 1.

## License

[MIT](LICENSE)
