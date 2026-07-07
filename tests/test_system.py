import numpy as np
import pytest

from lorenz.system import LorenzParams, integrate_rk4, lorenz_rhs


class TestLorenzParams:
    def test_classic_defaults(self):
        p = LorenzParams()
        assert p.sigma == 10.0
        assert p.rho == 28.0
        assert p.beta == pytest.approx(8.0 / 3.0)

    def test_rejects_non_finite(self):
        with pytest.raises(ValueError):
            LorenzParams(sigma=float("nan"))

    def test_fixed_points_below_rho_one(self):
        p = LorenzParams(rho=0.5)
        (origin,) = p.fixed_points
        np.testing.assert_allclose(origin, 0.0)

    def test_fixed_points_are_equilibria(self):
        p = LorenzParams()
        for fp in p.fixed_points:
            np.testing.assert_allclose(lorenz_rhs(fp, p), 0.0, atol=1e-12)


class TestRhs:
    def test_known_value(self):
        p = LorenzParams()
        deriv = lorenz_rhs(np.array([1.0, 2.0, 3.0]), p)
        np.testing.assert_allclose(deriv, [10.0, 23.0, -6.0])

    def test_batch_shape(self):
        p = LorenzParams()
        states = np.random.default_rng(0).normal(size=(5, 3))
        assert lorenz_rhs(states, p).shape == (5, 3)


class TestIntegrateRK4:
    def test_output_shape(self):
        traj = integrate_rk4(np.array([1.0, 1.0, 1.0]), LorenzParams(), n_steps=100)
        assert traj.shape == (101, 3)

    def test_batch_output_shape(self):
        starts = np.ones((4, 3))
        traj = integrate_rk4(starts, LorenzParams(), n_steps=50)
        assert traj.shape == (51, 4, 3)

    def test_first_entry_is_initial_state(self):
        start = np.array([1.0, 2.0, 3.0])
        traj = integrate_rk4(start, LorenzParams(), n_steps=10)
        np.testing.assert_array_equal(traj[0], start)

    def test_fixed_point_stays_fixed(self):
        p = LorenzParams()
        c_plus = p.fixed_points[1]
        traj = integrate_rk4(c_plus, p, dt=0.005, n_steps=200)
        np.testing.assert_allclose(traj[-1], c_plus, atol=1e-9)

    def test_trajectory_stays_bounded(self):
        traj = integrate_rk4(np.array([1.0, 1.0, 1.0]), LorenzParams(), n_steps=20_000)
        assert np.all(np.isfinite(traj))
        assert np.abs(traj).max() < 100.0

    def test_convergence_order(self):
        """Halving dt should reduce error by roughly 2**4 for an RK4 scheme."""
        p = LorenzParams()
        start = np.array([1.0, 1.0, 1.0])
        t_final = 0.5
        reference = integrate_rk4(start, p, dt=t_final / 6400, n_steps=6400)[-1]
        err_coarse = np.linalg.norm(
            integrate_rk4(start, p, dt=t_final / 50, n_steps=50)[-1] - reference
        )
        err_fine = np.linalg.norm(
            integrate_rk4(start, p, dt=t_final / 100, n_steps=100)[-1] - reference
        )
        assert err_coarse / err_fine > 10.0

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            integrate_rk4(np.ones(3), LorenzParams(), dt=-0.1)
        with pytest.raises(ValueError):
            integrate_rk4(np.ones(3), LorenzParams(), n_steps=0)
        with pytest.raises(ValueError):
            integrate_rk4(np.ones(4), LorenzParams())
