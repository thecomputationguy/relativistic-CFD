# src/grid/cartesian.py
"""Uniform 2D Cartesian (x, y) finite-volume grid.

References:
    - LeVeque (2002), Finite Volume Methods for Hyperbolic Problems, CUP.
    - Arfken, Weber, & Harris (2013), Mathematical Methods for Physicists, Academic Press.
"""

from __future__ import annotations

from typing import Any

from src.grid.base import Grid


class CartesianGrid(Grid):
    """Uniform 2D Cartesian grid with scale factors h1 = 1, h2 = 1.

    In flat Cartesian coordinates, basis vectors are constant everywhere, so
    all geometric source terms vanish (Arfken, Weber, & Harris 2013).
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        x_min: float = 0.0,
        x_max: float = 1.0,
        y_min: float = 0.0,
        y_max: float = 1.0,
        ng: int = 2,
        dtype: Any = None,
    ) -> None:
        if x_max <= x_min:
            raise ValueError(f"x_max ({x_max}) must be greater than x_min ({x_min}).")
        if y_max <= y_min:
            raise ValueError(f"y_max ({y_max}) must be greater than y_min ({y_min}).")

        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)

        super().__init__(n1=nx, n2=ny, ng=ng, dtype=dtype)

    @property
    def geometry_name(self) -> str:
        return "cartesian"

    @property
    def nx(self) -> int:
        return self.n1

    @property
    def ny(self) -> int:
        return self.n2

    @property
    def x(self) -> Any:
        return self.q1

    @property
    def y(self) -> Any:
        return self.q2

    def _build_geometry(self) -> None:
        xp = self.xp
        dt = self.dtype

        dx_val = (self.x_max - self.x_min) / self.n1
        dy_val = (self.y_max - self.y_min) / self.n2

        ix = xp.arange(-self.ng, self.n1 + self.ng + 1, dtype=dt)
        iy = xp.arange(-self.ng, self.n2 + self.ng + 1, dtype=dt)

        self.q1_edges = self.x_min + ix * dx_val
        self.q2_edges = self.y_min + iy * dy_val

        self.q1_centers = 0.5 * (self.q1_edges[:-1] + self.q1_edges[1:])
        self.q2_centers = 0.5 * (self.q2_edges[:-1] + self.q2_edges[1:])

        self.dq1 = self.q1_edges[1:] - self.q1_edges[:-1]
        self.dq2 = self.q2_edges[1:] - self.q2_edges[:-1]

        # Matrix-style indexing="ij" (NumPy API Reference)
        self.q1, self.q2 = xp.meshgrid(self.q1_centers, self.q2_centers, indexing="ij")

        # Scale factors h1 = 1, h2 = 1 (Arfken, Weber, & Harris 2013)
        self.h1 = xp.ones(self.total_shape, dtype=dt)
        self.h2 = xp.ones(self.total_shape, dtype=dt)

        # Physical cell widths (dl1 = dx, dl2 = dy)
        n1_tot, n2_tot = self.total_shape
        self.dl1 = self.dq1[:, None] * xp.ones((1, n2_tot), dtype=dt)
        self.dl2 = xp.ones((n1_tot, 1), dtype=dt) * self.dq2[None, :]

        # Cell area (volume per unit depth) and face lengths (areas per unit depth)
        self.cell_volume = self.dq1[:, None] * self.dq2[None, :]
        self.face_area_1 = xp.ones((n1_tot + 1, 1), dtype=dt) * self.dq2[None, :]
        self.face_area_2 = self.dq1[:, None] * xp.ones((1, n2_tot + 1), dtype=dt)

    def to_cartesian(self) -> tuple[Any, Any]:
        return self.q1, self.q2

    def to_cartesian_edges(self) -> tuple[Any, Any]:
        return self.xp.meshgrid(self.q1_edges, self.q2_edges, indexing="ij")

    def geometric_source_terms(
        self,
        rho: Any,
        v1: Any,
        v2: Any,
        pressure: Any,
        angular_momentum_mode: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        """Return zero geometric source terms for flat Cartesian coordinates."""
        self._validate_interior_arrays(rho=rho, v1=v1, v2=v2, pressure=pressure)
        zeros = self.xp.zeros_like(rho)
        return zeros, zeros, zeros, zeros