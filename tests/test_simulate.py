import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from lorenz.animate import render_animation
from lorenz.plot import plot_butterfly, plot_separation
from lorenz.simulate import simulate, simulate_twins
from lorenz.system import LorenzParams


class TestSimulateTwins:
    def test_shapes_and_time_axis(self):
        result = simulate_twins(n_steps=500, dt=0.01)
        assert result.primary.shape == (501, 3)
        assert result.twin.shape == (501, 3)
        assert result.time[0] == 0.0
        assert result.time[-1] == pytest.approx(5.0)

    def test_initial_separation_equals_perturbation(self):
        result = simulate_twins(perturbation=1e-3, n_steps=10)
        assert result.separation[0] == pytest.approx(1e-3)

    def test_chaotic_divergence(self):
        """With classic parameters the twins must separate by orders of magnitude."""
        result = simulate_twins(n_steps=10_000)
        assert result.separation[-1] > 1.0
        assert result.separation[-1] / result.separation[0] > 1e3

    def test_stable_regime_no_divergence(self):
        """For rho < 1 all trajectories collapse onto the origin."""
        result = simulate_twins(params=LorenzParams(rho=0.5), n_steps=10_000)
        assert result.separation[-1] < result.separation[0]
        np.testing.assert_allclose(result.primary[-1], 0.0, atol=1e-3)

    def test_simulate_single(self):
        traj = simulate(n_steps=100)
        assert traj.shape == (101, 3)


class TestRendering:
    def test_static_figures_build(self):
        result = simulate_twins(n_steps=300)
        for fig in (plot_butterfly(result), plot_separation(result)):
            assert fig.axes
            matplotlib.pyplot.close(fig)

    def test_gif_render_smoke(self, tmp_path):
        result = simulate_twins(n_steps=240)
        out = render_animation(
            tmp_path / "mini.gif", fps=10, result=result, steps_per_frame=60, dpi=50
        )
        assert out.exists()
        assert out.stat().st_size > 0

    def test_rejects_unknown_format(self, tmp_path):
        with pytest.raises(ValueError):
            render_animation(tmp_path / "clip.webm")
