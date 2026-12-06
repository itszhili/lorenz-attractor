# lorenz-attractor

This project commemorates my learning journey in the Complex Adaptive Systems
Program. My studies of artificial neural networks and the dynamics of complex
systems have deeply inspired me. It is a delightful memory of my academic
journey in Europe.

<p align="center">
  <img src="assets/lorenz.gif" alt="Green and blue trajectories, starting 0.001 apart, tracing the Lorenz butterfly attractor" width="560">
</p>

<p align="center">
  <a href="https://github.com/itszhili/lorenz-attractor/actions/workflows/ci.yml"><img src="https://github.com/itszhili/lorenz-attractor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license"></a>
</p>

Simulate and visualize the **Lorenz butterfly attractor**: two trajectories
whose initial conditions differ by just `0.001` separate over time, illustrating
sensitive dependence on initial conditions.

The Lorenz system (Lorenz, 1963) is:

```math
\dot{x} = \sigma (y - x), \qquad
\dot{y} = x (\rho - z) - y, \qquad
\dot{z} = x y - \beta z
```

Trajectories are integrated with a vectorized, fourth-order Runge–Kutta (RK4)
method. Visualizations use the fixed *x–z* projection. The bundled GIF uses the
classic parameters (`sigma=10`, `rho=28`, `beta=8/3`), 12,000 integration
steps, 15 frames per second, and 25 integration steps per frame. Its duration
is about 29 seconds as a GIF. The reference trajectory is deep green
(`#16803C`); the perturbed trajectory is vivid blue (`#246BFE`).

## Features

- Typed numerical core using NumPy and Matplotlib
- RK4 integration of one trajectory or a batch of initial conditions
- Twin-trajectory simulation with separation diagnostics
- Static attractor and separation plots
- Fading-trail GIF and MP4 animation export
- `lorenz` command-line interface

## Installation

```bash
git clone https://github.com/itszhili/lorenz-attractor.git
cd lorenz-attractor
pip install -e ".[dev]"
```

Requires Python 3.10 or later. The editable install includes the development
tools (`pytest`, `pytest-cov`, and `ruff`). MP4 export additionally requires
FFmpeg to be installed and available on `PATH`; GIF export uses Pillow through
Matplotlib.

## Quick start

### Command line

```bash
# Create the animated butterfly shown above
lorenz animate -o assets/lorenz.gif

# Save a static attractor plot
lorenz plot -o butterfly.png

# Plot the distance between the twin trajectories on a log scale
lorenz separation -o separation.png

# Explore a non-chaotic regime with rho = 15
lorenz plot -o calm.png --rho 15
```

The CLI defaults to `sigma=10`, `rho=28`, `beta=8/3`, `dt=0.005`,
12,000 integration steps, and an initial x-offset of `0.001`. For `animate`,
the defaults are 15 FPS, 25 integration steps per frame, a 4,000-point trail,
100 DPI, and a 60 ms animation interval. The nominal duration is 32 seconds;
Pillow rounds GIF frame delays to 10 ms, so the bundled GIF is 28.8 seconds.
All settings can be changed with command-line options; run
`lorenz animate --help` for the complete list.

### Quick-start script

From the project root, run (no package install is required):

```bash
python run.py
```

This writes `output.gif` in the current directory. The script uses the Python
API defaults: 10,000 integration steps, 15 FPS, and 25 integration steps per
frame (about 24 seconds as a GIF).

### Python API

```python
from lorenz import LorenzParams, plot_butterfly, simulate_twins
from lorenz.animate import render_animation

result = simulate_twins(
    params=LorenzParams(),
    perturbation=1e-3,
    n_steps=12_000,
)
print(f"Final separation: {result.separation[-1]:.2f}")

plot_butterfly(result).savefig("butterfly.png", dpi=150)
render_animation(
    "lorenz.gif",
    result=result,
    fps=15,
    steps_per_frame=25,
)
```

The Python simulation helpers default to 10,000 steps and `dt=0.005`.
`render_animation` itself defaults to 30 FPS; the example specifies 15 FPS to
match the bundled GIF. `simulate_twins` returns a `TwinResult` containing the
time axis, both trajectories, system parameters, and their Euclidean separation
over time.

## Project structure

```text
lorenz-attractor/
├── src/lorenz/
│   ├── system.py      # Lorenz equations, parameters, fixed points, RK4 integrator
│   ├── simulate.py    # Single/twin trajectory helpers and separation metrics
│   ├── plot.py        # Static attractor and separation plots
│   ├── animate.py     # Fading-trail animation and GIF/MP4 export
│   ├── cli.py         # `lorenz` command-line interface
│   └── __init__.py    # Public package exports
├── tests/             # Numerical, physics, and rendering tests
├── assets/            # README GIF and other project images
├── run.py             # Quick-start script that writes output.gif
├── requirements.txt   # Runtime dependencies
├── pyproject.toml      # Packaging, CLI entry point, and tool configuration
└── .github/workflows/ # CI: Ruff and pytest on Python 3.10–3.12
```

## The physics in brief

For the classic parameters (`sigma=10`, `rho=28`, `beta=8/3`), the Lorenz
system has a chaotic attractor: nearby trajectories typically separate
exponentially at first, then remain within a bounded region. Each trajectory
circles one lobe an unpredictable number of times before switching to the
other. For the same `sigma` and `beta`, the two nonzero fixed points are stable
for `1 < rho` below the Hopf bifurcation near `rho = 24.74`; at `rho=15`,
trajectories settle to one of them instead of tracing the chaotic attractor.
For `rho < 1`, trajectories converge to the origin.

## Regenerating the README animation

The following command regenerates the bundled GIF with the settings used for
the image above:

```bash
lorenz animate -o assets/lorenz.gif --steps 12000 --fps 15 --steps-per-frame 25
```

The nominal output duration is approximately
`steps / steps-per-frame / fps` seconds (32 seconds here). Pillow stores GIF
frame delays in 10 ms increments, so the bundled GIF is 28.8 seconds. An MP4
uses the nominal frame rate; use an `.mp4` output path to export one. FFmpeg
must be installed and on `PATH`.

## Testing and linting

```bash
pytest --cov=lorenz
ruff check src tests
```

The tests cover RK4 convergence, analytical fixed points, bounded trajectories,
chaotic divergence, convergence to the origin for `rho < 1`, and basic plot and
GIF rendering.

## License

[MIT](LICENSE)
