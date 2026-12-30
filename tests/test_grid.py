# tests/test_grid.py
"""Unit and verification tests for src/grid/ (Grid, CartesianGrid, PolarGrid).

Mathematical and numerical verification references:
    - LeVeque (2002), Finite Volume Methods for Hyperbolic Problems, CUP
      (telescoping conservation and ghost-cell layout).
    - Toro (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, Springer
      (semi-discrete finite-volume divergence).
    - Mignone et al. (2007), ApJS, 170, 228
      (exact annular-sector areas and logarithmic radial spacing).
    - Skinner & Ostriker (2010), ApJS, 188, 290
      (hydrostatic uniform-pressure cancellation using r_mid and angular-momentum mode).
    - Landau & Lifshitz (1987), Fluid Mechanics, 2nd ed., Pergamon
      (polar momentum flux tensor source terms).
    - Arfken, Weber, & Harris (2013), Mathematical Methods for Physicists, Academic Press
      (scale factors and orthogonal curvilinear basis vectors).
    - Matplotlib API Reference (pcolormesh corner array shape (n1 + 1, n2 + 1)).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from src import backend
from src.grid import CartesianGrid, Grid, PolarGrid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cartesian_grid() -> CartesianGrid:
    return CartesianGrid(
        nx=20,
        ny=12,
        x_min=-1.5,
        x_max=3.5,
        y_min=0.5,
        y_max=3.5,
        ng=2,
    )


@pytest.fixture(params=[True, False], ids=["log_radial", "uniform_radial"])
def polar_grid(request: pytest.FixtureRequest) -> PolarGrid:
    # r_min = 3.5 ensures strictly positive inner ghost radii for ng = 2 in uniform mode.
    return PolarGrid(
        nr=16,
        nphi=24,
        r_min=3.5,
        r_max=19.5,
        phi_min=0.0,
        phi_max=2.0 * math.pi,
        log_radial=request.param,
        ng=2,
    )


@pytest.fixture(
    params=["cartesian", "polar_log", "polar_uniform"],
)
def any_grid(request: pytest.FixtureRequest) -> Grid:
    if request.param == "cartesian":
        return CartesianGrid(nx=10, ny=8, x_min=-1.0, x_max=2.0, y_min=-2.0, y_max=4.0, ng=2)
    return PolarGrid(
        nr=10,
        nphi=12,
        r_min=3.5,
        r_max=15.5,
        phi_min=0.0,
        phi_max=2.0 * math.pi,
        log_radial=(request.param == "polar_log"),
        ng=2,
    )


# ---------------------------------------------------------------------------
# 1. Abstract Base Class & Validation
# ---------------------------------------------------------------------------


def test_grid_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        Grid(n1=8, n2=8)  # type: ignore[abstract]


def test_incomplete_subclass_cannot_be_instantiated() -> None:
    class IncompleteGrid(Grid):
        @property
        def geometry_name(self) -> str:
            return "incomplete"

        def _build_geometry(self) -> None:
            pass

        def to_cartesian(self) -> tuple[Any, Any]:
            return self.q1, self.q2

        # Missing to_cartesian_edges and geometric_source_terms

    with pytest.raises(TypeError):
        IncompleteGrid(n1=4, n2=4)  # type: ignore[abstract]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"nx": 0, "ny": 4}, "Grid dimensions"),
        ({"nx": 4, "ny": -2}, "Grid dimensions"),
        ({"nx": 4, "ny": 4, "ng": -1}, "ghost cells"),
        ({"nx": 4, "ny": 4, "x_min": 2.0, "x_max": 2.0}, "x_max"),
        ({"nx": 4, "ny": 4, "x_min": 3.0, "x_max": 1.0}, "x_max"),
        ({"nx": 4, "ny": 4, "y_min": 1.0, "y_max": 1.0}, "y_max"),
        ({"nx": 4, "ny": 4, "y_min": 5.0, "y_max": -1.0}, "y_max"),
    ],
)
def test_cartesian_invalid_constructor_args(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CartesianGrid(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"nr": 0, "nphi": 4}, "Grid dimensions"),
        ({"nr": 4, "nphi": 0}, "Grid dimensions"),
        ({"nr": 4, "nphi": 4, "ng": -1}, "ghost cells"),
        ({"nr": 4, "nphi": 4, "r_min": 0.0}, "strictly positive"),
        ({"nr": 4, "nphi": 4, "r_min": -1.0}, "strictly positive"),
        ({"nr": 4, "nphi": 4, "r_min": 5.0, "r_max": 5.0}, "r_max"),
        ({"nr": 4, "nphi": 4, "r_min": 6.0, "r_max": 2.0}, "r_max"),
        ({"nr": 4, "nphi": 4, "phi_min": 1.0, "phi_max": 1.0}, "phi_max"),
        ({"nr": 4, "nphi": 4, "phi_min": 2.0, "phi_max": 0.5}, "phi_max"),
        # Uniform radial spacing: dr = (10 - 1.5) / 5 = 1.7 -> inner ghost edge = 1.5 - 3.4 = -1.9
        (
            {"nr": 5, "nphi": 4, "r_min": 1.5, "r_max": 10.0, "log_radial": False, "ng": 2},
            "non-positive",
        ),
    ],
)
def test_polar_invalid_constructor_args(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PolarGrid(**kwargs)


# ---------------------------------------------------------------------------
# 2. Shapes, Aliases, Ghost-Cell Layout, Backend & Dtype
# ---------------------------------------------------------------------------


def test_array_shapes_and_interior_slice(any_grid: Grid) -> None:
    n1, n2, ng = any_grid.n1, any_grid.n2, any_grid.ng
    tot = (n1 + 2 * ng, n2 + 2 * ng)

    assert any_grid.total_shape == tot
    assert any_grid.interior_shape == (n1, n2)
    assert any_grid.interior == (slice(ng, ng + n1), slice(ng, ng + n2))

    assert any_grid.q1_edges.shape == (tot[0] + 1,)
    assert any_grid.q2_edges.shape == (tot[1] + 1,)
    assert any_grid.q1_centers.shape == (tot[0],)
    assert any_grid.q2_centers.shape == (tot[1],)
    assert any_grid.dq1.shape == (tot[0],)
    assert any_grid.dq2.shape == (tot[1],)

    for arr in (
        any_grid.q1,
        any_grid.q2,
        any_grid.h1,
        any_grid.h2,
        any_grid.dl1,
        any_grid.dl2,
        any_grid.cell_volume,
        any_grid.obstacle_mask,
    ):
        assert arr.shape == tot

    assert any_grid.face_area_1.shape == (tot[0] + 1, tot[1])
    assert any_grid.face_area_2.shape == (tot[0], tot[1] + 1)
    assert any_grid.xp is backend.xp


def test_cartesian_properties_and_geometry(cartesian_grid: CartesianGrid) -> None:
    g = cartesian_grid
    assert g.geometry_name == "cartesian"
    assert g.nx == g.n1
    assert g.ny == g.n2
    assert g.x is g.q1
    assert g.y is g.q2

    # Scale factors h1 = h2 = 1 (Arfken, Weber, & Harris 2013)
    np.testing.assert_array_equal(g.h1, 1.0)
    np.testing.assert_array_equal(g.h2, 1.0)

    dx = (g.x_max - g.x_min) / g.nx
    dy = (g.y_max - g.y_min) / g.ny
    np.testing.assert_allclose(g.dq1, dx, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g.dq2, dy, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g.dl1, dx, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g.dl2, dy, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g.cell_volume, dx * dy, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g.face_area_1, dy, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g.face_area_2, dx, rtol=1e-13, atol=1e-13)

    # Interior domain edges match bounds exactly
    assert math.isclose(float(g.q1_edges[g.ng]), g.x_min, rel_tol=1e-14, abs_tol=1e-14)
    assert math.isclose(float(g.q1_edges[g.ng + g.nx]), g.x_max, rel_tol=1e-14, abs_tol=1e-14)
    assert math.isclose(float(g.q2_edges[g.ng]), g.y_min, rel_tol=1e-14, abs_tol=1e-14)
    assert math.isclose(float(g.q2_edges[g.ng + g.ny]), g.y_max, rel_tol=1e-14, abs_tol=1e-14)

    # Total interior area equals (x_max - x_min) * (y_max - y_min)
    expected_area = (g.x_max - g.x_min) * (g.y_max - g.y_min)
    assert math.isclose(float(g.cell_volume[g.interior].sum()), expected_area, rel_tol=1e-13)

    # to_cartesian / to_cartesian_edges match stored coordinates and pcolormesh corners
    cx, cy = g.to_cartesian()
    np.testing.assert_array_equal(cx, g.x)
    np.testing.assert_array_equal(cy, g.y)
    ex, ey = g.to_cartesian_edges()
    assert ex.shape == (g.total_shape[0] + 1, g.total_shape[1] + 1)
    assert ey.shape == (g.total_shape[0] + 1, g.total_shape[1] + 1)
    s1 = slice(g.ng, g.ng + g.nx + 1)
    s2 = slice(g.ng, g.ng + g.ny + 1)
    assert ex[s1, s2].shape == (g.nx + 1, g.ny + 1)


def test_polar_properties_scale_factors_and_area(polar_grid: PolarGrid) -> None:
    g = polar_grid
    assert g.geometry_name == "polar"
    assert g.nr == g.n1
    assert g.nphi == g.n2
    assert g.r is g.q1
    assert g.phi is g.q2

    # All radii (including inner ghost cells) must stay strictly positive
    assert np.all(g.q1_edges > 0.0)
    assert np.all(g.q1_centers > 0.0)

    # Bounds match interior edges
    assert math.isclose(float(g.q1_edges[g.ng]), g.r_min, rel_tol=1e-13)
    assert math.isclose(float(g.q1_edges[g.ng + g.nr]), g.r_max, rel_tol=1e-13)
    assert math.isclose(float(g.q2_edges[g.ng]), g.phi_min, rel_tol=1e-13, abs_tol=1e-13)
    assert math.isclose(float(g.q2_edges[g.ng + g.nphi]), g.phi_max, rel_tol=1e-13)

    # Scale factors: h1 = 1, h2 = r (Stone & Norman 1992; Arfken et al. 2013)
    np.testing.assert_array_equal(g.h1, 1.0)
    np.testing.assert_allclose(g.h2, g.r, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(g.cell_volume, g.dl1 * g.dl2, rtol=1e-13, atol=1e-13)

    # Exact annular-sector area: 0.5 * (r_max^2 - r_min^2) * (phi_max - phi_min) (Mignone et al. 2007)
    expected_area = 0.5 * (g.r_max**2 - g.r_min**2) * (g.phi_max - g.phi_min)
    actual_area = float(g.cell_volume[g.interior].sum())
    assert math.isclose(actual_area, expected_area, rel_tol=1e-13)

    # Arithmetic midpoint check: r_mid = 0.5 * (r_- + r_+)
    np.testing.assert_allclose(
        g.q1_centers,
        0.5 * (g.q1_edges[:-1] + g.q1_edges[1:]),
        rtol=1e-14,
        atol=1e-14,
    )

    # Spacing consistency
    if g.log_radial:
        # Constant relative resolution dr / r (Mignone et al. 2007)
        rel_edge = g.dq1 / g.q1_edges[:-1]
        rel_center = g.dq1 / g.q1_centers
        np.testing.assert_allclose(rel_edge, rel_edge[0], rtol=1e-12)
        np.testing.assert_allclose(rel_center, rel_center[0], rtol=1e-12)
    else:
        dr_expected = (g.r_max - g.r_min) / g.nr
        np.testing.assert_allclose(g.dq1, dr_expected, rtol=1e-13, atol=1e-13)


def test_polar_partial_sector_area_and_roundtrip() -> None:
    g = PolarGrid(
        nr=12,
        nphi=10,
        r_min=1.5,
        r_max=12.0,
        phi_min=-math.pi / 4.0,
        phi_max=math.pi / 3.0,
        log_radial=True,
        ng=2,
    )
    expected_area = 0.5 * (12.0**2 - 1.5**2) * (g.phi_max - g.phi_min)
    assert math.isclose(float(g.cell_volume[g.interior].sum()), expected_area, rel_tol=1e-13)

    x, y = g.to_cartesian()
    np.testing.assert_allclose(np.hypot(x, y), g.r, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.arctan2(y, x), g.phi, rtol=1e-13, atol=1e-13)


def test_polar_coordinate_mapping_and_orthogonality(polar_grid: PolarGrid) -> None:
    g = polar_grid
    x, y = g.to_cartesian()
    np.testing.assert_allclose(np.hypot(x, y), g.r, rtol=1e-13, atol=1e-13)

    phi_wrapped = np.mod(np.arctan2(y, x), 2.0 * math.pi)
    expected_wrapped = np.mod(g.phi, 2.0 * math.pi)
    np.testing.assert_allclose(np.cos(phi_wrapped), np.cos(expected_wrapped), atol=1e-13)
    np.testing.assert_allclose(np.sin(phi_wrapped), np.sin(expected_wrapped), atol=1e-13)

    # Interior corner shapes match Matplotlib pcolormesh(..., shading="flat") convention
    xe, ye = g.to_cartesian_edges()
    s1 = slice(g.ng, g.ng + g.nr + 1)
    s2 = slice(g.ng, g.ng + g.nphi + 1)
    assert xe[s1, s2].shape == (g.nr + 1, g.nphi + 1)
    assert ye[s1, s2].shape == (g.nr + 1, g.nphi + 1)

    # Radial segment vector and constant-radius azimuthal chord must be orthogonal
    # (Arfken, Weber, & Harris 2013).
    x_in_mid = 0.5 * (xe[:-1, :-1] + xe[:-1, 1:])
    y_in_mid = 0.5 * (ye[:-1, :-1] + ye[:-1, 1:])
    x_out_mid = 0.5 * (xe[1:, :-1] + xe[1:, 1:])
    y_out_mid = 0.5 * (ye[1:, :-1] + ye[1:, 1:])
    rx, ry = x_out_mid - x_in_mid, y_out_mid - y_in_mid

    tx = xe[:-1, 1:] - xe[:-1, :-1]
    ty = ye[:-1, 1:] - ye[:-1, :-1]
    dot_norm = (rx * tx + ry * ty) / (np.hypot(rx, ry) * np.hypot(tx, ty))
    np.testing.assert_allclose(dot_norm, 0.0, atol=1e-13)


def test_ng_zero_works_cleanly() -> None:
    cg = CartesianGrid(nx=6, ny=5, ng=0)
    pg = PolarGrid(nr=6, nphi=8, r_min=1.0, r_max=5.0, log_radial=False, ng=0)
    for g in (cg, pg):
        assert g.total_shape == g.interior_shape
        assert g.interior == (slice(0, g.n1), slice(0, g.n2))
        f1 = np.ones((g.n1 + 1, g.n2))
        f2 = np.zeros((g.n1, g.n2 + 1))
        assert g.flux_divergence(f1, f2).shape == g.interior_shape
        xe, ye = g.to_cartesian_edges()
        assert xe.shape == (g.n1 + 1, g.n2 + 1)
        assert ye.shape == (g.n1 + 1, g.n2 + 1)


def test_dtype_propagation() -> None:
    cg = CartesianGrid(nx=8, ny=8, dtype=np.float32)
    pg = PolarGrid(nr=8, nphi=8, dtype=np.float32)
    for g in (cg, pg):
        for arr in (
            g.q1_edges,
            g.q2_edges,
            g.q1_centers,
            g.q2_centers,
            g.q1,
            g.q2,
            g.h1,
            g.h2,
            g.dl1,
            g.dl2,
            g.cell_volume,
            g.face_area_1,
            g.face_area_2,
        ):
            assert arr.dtype == np.float32
        assert g.obstacle_mask.dtype == bool


# ---------------------------------------------------------------------------
# 3. Flux Divergence, Analytical Accuracy & Global Conservation
# ---------------------------------------------------------------------------


def test_cartesian_exact_linear_flux_divergence(cartesian_grid: CartesianGrid) -> None:
    """For F(x, y) = (a*x + b, c*y + d), div(F) = a + c exactly (LeVeque 2002)."""
    g = cartesian_grid
    a, b, c, d = 2.5, -1.2, -0.75, 4.0

    xe = g.q1_edges[g.ng : g.ng + g.nx + 1, None]
    ye = g.q2_edges[None, g.ng : g.ng + g.ny + 1]
    f1 = (a * xe + b) * np.ones((1, g.ny))
    f2 = (c * ye + d) * np.ones((g.nx, 1))

    div = g.flux_divergence(f1, f2)
    np.testing.assert_allclose(div, a + c, rtol=1e-12, atol=1e-12)


def test_polar_exact_analytical_flux_divergence(polar_grid: PolarGrid) -> None:
    """For F(r, phi) = (a*r + b/r, c*phi), the discrete midpoint divergence
    equals 2*a + c / r_mid to machine precision on both uniform and log grids
    (Toro 2009; Mignone et al. 2007)."""
    g = polar_grid
    a, b, c = 1.75, -3.2, 0.85

    re = g.q1_edges[g.ng : g.ng + g.nr + 1, None]
    phie = g.q2_edges[None, g.ng : g.ng + g.nphi + 1]
    f1 = (a * re + b / re) * np.ones((1, g.nphi))
    f2 = (c * phie) * np.ones((g.nr, 1))

    div = g.flux_divergence(f1, f2)
    expected = 2.0 * a + c / g.q1[g.interior]
    np.testing.assert_allclose(div, expected, rtol=1e-12, atol=1e-12)


def test_telescoping_conservation_random_fluxes(any_grid: Grid) -> None:
    """Sum of V_{i,j} * div(F)_{i,j} must equal net domain boundary flux
    to floating-point precision (LeVeque 2002)."""
    g = any_grid
    rng = np.random.default_rng(42)
    f1 = rng.standard_normal((g.n1 + 1, g.n2))
    f2 = rng.standard_normal((g.n1, g.n2 + 1))

    div = g.flux_divergence(f1, f2)
    interior_sum = float(np.sum(g.cell_volume[g.interior] * div))

    a1 = g.face_area_1[g.ng : g.ng + g.n1 + 1, g.interior[1]]
    a2 = g.face_area_2[g.interior[0], g.ng : g.ng + g.n2 + 1]
    boundary_sum = float(
        np.sum(f1[-1, :] * a1[-1, :] - f1[0, :] * a1[0, :])
        + np.sum(f2[:, -1] * a2[:, -1] - f2[:, 0] * a2[:, 0])
    )
    assert math.isclose(interior_sum, boundary_sum, rel_tol=1e-12, abs_tol=1e-12)


def test_periodic_zero_net_flux_conservation(polar_grid: PolarGrid) -> None:
    """With zero radial boundary fluxes and periodic phi fluxes, total integral
    change vanishes to machine precision (LeVeque 2002)."""
    g = polar_grid
    rng = np.random.default_rng(123)
    f1 = rng.standard_normal((g.nr + 1, g.nphi))
    f1[0, :] = 0.0
    f1[-1, :] = 0.0
    f2 = rng.standard_normal((g.nr, g.nphi + 1))
    f2[:, -1] = f2[:, 0]

    net_change = float(np.sum(g.cell_volume[g.interior] * g.flux_divergence(f1, f2)))
    assert math.isclose(net_change, 0.0, abs_tol=1e-12)


def test_flux_divergence_3d_batched(any_grid: Grid) -> None:
    g = any_grid
    rng = np.random.default_rng(7)
    n_vars = 4
    f1 = rng.standard_normal((n_vars, g.n1 + 1, g.n2))
    f2 = rng.standard_normal((n_vars, g.n1, g.n2 + 1))

    div_batch = g.flux_divergence(f1, f2)
    assert div_batch.shape == (n_vars, g.n1, g.n2)
    for k in range(n_vars):
        np.testing.assert_allclose(div_batch[k], g.flux_divergence(f1[k], f2[k]), rtol=1e-14)


def test_flux_divergence_invalid_shapes(cartesian_grid: CartesianGrid) -> None:
    g = cartesian_grid
    ok_f1 = np.zeros((g.nx + 1, g.ny))
    ok_f2 = np.zeros((g.nx, g.ny + 1))

    with pytest.raises(ValueError, match="f1 trailing shape"):
        g.flux_divergence(np.zeros((g.nx, g.ny)), ok_f2)

    with pytest.raises(ValueError, match="f2 trailing shape"):
        g.flux_divergence(ok_f1, np.zeros((g.nx, g.ny)))

    with pytest.raises(ValueError, match="Leading batch shapes"):
        g.flux_divergence(np.zeros((2, g.nx + 1, g.ny)), np.zeros((3, g.nx, g.ny + 1)))

    with pytest.raises(ValueError, match="Leading batch shapes"):
        g.flux_divergence(np.zeros((2, g.nx + 1, g.ny)), ok_f2)


# ---------------------------------------------------------------------------
# 4. Geometric Source Terms & Hydrostatic Balance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ang_mom_mode", [False, True])
def test_cartesian_geometric_sources_are_zero(
    cartesian_grid: CartesianGrid,
    ang_mom_mode: bool,
) -> None:
    g = cartesian_grid
    rng = np.random.default_rng(1)
    rho = rng.uniform(0.5, 2.0, g.interior_shape)
    v1 = rng.standard_normal(g.interior_shape)
    v2 = rng.standard_normal(g.interior_shape)
    p = rng.uniform(0.1, 3.0, g.interior_shape)

    s_rho, s_m1, s_m2, s_e = g.geometric_source_terms(
        rho, v1, v2, p, angular_momentum_mode=ang_mom_mode
    )
    for src in (s_rho, s_m1, s_m2, s_e):
        assert src.shape == g.interior_shape
        np.testing.assert_array_equal(src, 0.0)


def test_polar_geometric_source_terms(polar_grid: PolarGrid) -> None:
    """Verify radial and azimuthal source terms in standard and angular-momentum
    modes (Landau & Lifshitz 1987; Skinner & Ostriker 2010)."""
    g = polar_grid
    rng = np.random.default_rng(9)
    rho = rng.uniform(0.5, 2.0, g.interior_shape)
    v_r = rng.standard_normal(g.interior_shape)
    v_phi = rng.standard_normal(g.interior_shape)
    p = rng.uniform(0.1, 5.0, g.interior_shape)
    r = g.r[g.interior]

    # Standard momentum mode: rho * v_phi
    s_rho, s_m1, s_m2, s_e = g.geometric_source_terms(
        rho, v_r, v_phi, p, angular_momentum_mode=False
    )
    np.testing.assert_array_equal(s_rho, 0.0)
    np.testing.assert_array_equal(s_e, 0.0)
    np.testing.assert_allclose(s_m1, (rho * v_phi**2 + p) / r, rtol=1e-13)
    np.testing.assert_allclose(s_m2, -(rho * v_r * v_phi) / r, rtol=1e-13)

    # Angular momentum mode: L = rho * r * v_phi -> src_mom2 == 0
    s_rho_L, s_m1_L, s_m2_L, s_e_L = g.geometric_source_terms(
        rho, v_r, v_phi, p, angular_momentum_mode=True
    )
    np.testing.assert_array_equal(s_rho_L, 0.0)
    np.testing.assert_array_equal(s_m2_L, 0.0)
    np.testing.assert_array_equal(s_e_L, 0.0)
    np.testing.assert_allclose(s_m1_L, (rho * v_phi**2 + p) / r, rtol=1e-13)


def test_polar_centrifugal_equilibrium_and_hydrostatic_balance(
    polar_grid: PolarGrid,
) -> None:
    """Verify exact cancellation of constant-pressure divergence with +P0 / r_mid
    (and contrast with the annular centroid radius) plus circular-orbit balance
    (Skinner & Ostriker 2010)."""
    g = polar_grid
    p0 = 2.5
    rho = np.ones(g.interior_shape)
    zeros = np.zeros(g.interior_shape)
    pressure = np.full(g.interior_shape, p0)

    f1 = np.full((g.nr + 1, g.nphi), p0)
    f2 = np.zeros((g.nr, g.nphi + 1))

    div_p = g.flux_divergence(f1, f2)
    _, src_m1, src_m2, _ = g.geometric_source_terms(rho, zeros, zeros, pressure)
    np.testing.assert_allclose(div_p, src_m1, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(src_m2, 0.0)

    # Using the area centroid r_c = (2/3)*(r_+^3 - r_-^3)/(r_+^2 - r_-^2) instead
    # of r_mid leaves a finite residual of order (dr / r)^2.
    r_minus = g.q1_edges[g.ng : g.ng + g.nr]
    r_plus = g.q1_edges[g.ng + 1 : g.ng + g.nr + 1]
    r_centroid = (2.0 / 3.0) * (r_plus**3 - r_minus**3) / (r_plus**2 - r_minus**2)
    src_centroid = (p0 / r_centroid)[:, None] * np.ones((1, g.nphi))
    assert float(np.max(np.abs(div_p - src_centroid))) > 1e-4

    # Pressure-free circular orbit balancing an inward gravity magnitude g_r = 1 / r^2
    r = g.r[g.interior]
    g_mag = 1.0 / r**2
    v_phi = np.sqrt(r * g_mag)
    _, src_centrifugal, _, _ = g.geometric_source_terms(rho, zeros, v_phi, zeros)
    np.testing.assert_allclose(src_centrifugal, rho * g_mag, rtol=1e-13)


@pytest.mark.parametrize("bad_arg", ["rho", "v1", "v2", "pressure"])
def test_geometric_source_terms_shape_validation(any_grid: Grid, bad_arg: str) -> None:
    kwargs = {
        name: np.ones(any_grid.interior_shape)
        for name in ("rho", "v1", "v2", "pressure")
    }
    kwargs[bad_arg] = np.ones((any_grid.n1 + 1, any_grid.n2))
    with pytest.raises(ValueError, match=bad_arg):
        any_grid.geometric_source_terms(**kwargs)


# ---------------------------------------------------------------------------
# 5. Obstacle Mask
# ---------------------------------------------------------------------------


def test_obstacle_mask_default_set_and_validation(any_grid: Grid) -> None:
    g = any_grid
    assert g.obstacle_mask.shape == g.total_shape
    assert g.obstacle_mask.dtype == bool
    assert not bool(np.any(g.obstacle_mask))

    # Accepts NumPy boolean array
    mask = np.zeros(g.total_shape, dtype=bool)
    mask[g.ng, g.ng] = True
    g.set_obstacle_mask(mask)
    assert g.obstacle_mask.dtype == bool
    assert bool(g.obstacle_mask[g.ng, g.ng])
    assert int(np.sum(g.obstacle_mask)) == 1

    # Accepts nested Python sequence and coerces to bool
    list_mask = [[0] * g.total_shape[1] for _ in range(g.total_shape[0])]
    list_mask[0][0] = 1
    g.set_obstacle_mask(list_mask)
    assert g.obstacle_mask.dtype == bool
    assert bool(g.obstacle_mask[0, 0])

    # Wrong shape raises ValueError
    with pytest.raises(ValueError, match="obstacle mask shape"):
        g.set_obstacle_mask(np.zeros(g.interior_shape, dtype=bool))