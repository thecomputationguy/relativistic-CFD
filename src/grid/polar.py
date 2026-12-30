# src/grid/polar.py
"""2D Polar (r, phi) finite-volume grid with optional logarithmic radial spacing.

References:
    - Mignone et al. (2007), ApJS, 170, 228 (exact annular-sector geometry, log spacing).
    - Skinner & Ostriker (2010), ApJS, 188, 290 (polar source terms, angular momentum mode).
    - Landau & Lifshitz (1987), Fluid Mechanics, 2nd ed., Pergamon (momentum flux tensor).
    - Stone & Norman (1992), ApJS, 80, 753 (scale factors h1 = 1, h2 = r).
    - Arfken, Weber, & Harris (2013), Mathematical Methods for Physicists, Academic Press.
"""

from __future__ import annotations

import math
from typing import Any

from src.grid.base import Grid


class PolarGrid(Grid):
    """2D Polar grid (r, phi) with scale factors h1 = 1, h2 = r.

    Supports uniform or logarithmic radial spacing (constant dr / r; Mignone
    et al. 2007). Uses the arithmetic midpoint r_mid = 0.5 * (r_left + r_right)
    as the cell center so that a uniform-pressure radial flux divergence
    (P0 * (r_+ - r_-) / (0.5 * (r_+^2 - r_-^2)) = P0 / r_mid) matches the
    +P0 / r_mid geometric source term to floating-point precision
    (Skinner & Ostriker 2010).
    """

    def __init__(
        self,
        nr: int,
        nphi: int,
        r_min: float = 1.5,
        r_max: float = 20.0,
        phi_min: float = 0.0,
        phi_max: float = 2.0 * math.pi,
        log_radial: bool = True,
        ng: int = 2,
        dtype: Any = None,
    ) -> None:
        if r_min <= 0.0:
            raise ValueError(f"r_min must be strictly positive, got {r_min}.")
        if r_max <= r_min:
            raise ValueError(f"r_max ({r_max}) must be greater than r_min ({r_min}).")
        if phi_max <= phi_min:
            raise ValueError(
                f"phi_max ({phi_max}) must be greater than phi_min ({phi_min})."
            )

        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.phi_min = float(phi_min)
        self.phi_max = float(phi_max)
        self.log_radial = bool(log_radial)

        super().__init__(n1=nr, n2=nphi, ng=ng, dtype=dtype)

    @property
    def geometry_name(self) -> str:
        return "polar"

    @property
    def nr(self) -> int:
        return self.n1

    @property
    def nphi(self) -> int:
        return self.n2

    @property
    def r(self) -> Any:
        return self.q1

    @property
    def phi(self) -> Any:
        return self.q2

    def _build_geometry(self) -> None:
        xp = self.xp
        dt = self.dtype

        ir = xp.arange(-self.ng, self.n1 + self.ng + 1, dtype=dt)
        iphi = xp.arange(-self.ng, self.n2 + self.ng + 1, dtype=dt)

        if self.log_radial:
            # Uniform spacing in ln(r) keeps ghost-cell radii strictly positive
            # and maintains constant dr / r across the disk (Mignone et al. 2007).
            dlog_r = math.log(self.r_max / self.r_min) / self.n1
            self.q1_edges = self.r_min * xp.exp(ir * dlog_r)
        else:
            dr_val = (self.r_max - self.r_min) / self.n1
            self.q1_edges = self.r_min + ir * dr_val
            if float(self.q1_edges[0]) <= 0.0:
                raise ValueError(
                    "Inner ghost-cell radius became non-positive with uniform spacing. "
                    "Increase r_min, increase nr, reduce ng, or set log_radial=True."
                )

        dphi_val = (self.phi_max - self.phi_min) / self.n2
        self.q2_edges = self.phi_min + iphi * dphi_val

        # Arithmetic midpoint r_mid preserves exact uniform-pressure balance
        # (Skinner & Ostriker 2010).
        self.q1_centers = 0.5 * (self.q1_edges[:-1] + self.q1_edges[1:])
        self.q2_centers = 0.5 * (self.q2_edges[:-1] + self.q2_edges[1:])

        self.dq1 = self.q1_edges[1:] - self.q1_edges[:-1]
        self.dq2 = self.q2_edges[1:] - self.q2_edges[:-1]

        self.q1, self.q2 = xp.meshgrid(self.q1_centers, self.q2_centers, indexing="ij")

        # Scale factors h1 = 1, h2 = r (Stone & Norman 1992; Arfken et al. 2013)
        self.h1 = xp.ones(self.total_shape, dtype=dt)
        self.h2 = self.q1.copy()

        # Physical cell widths: dr and r_mid * dphi
        n1_tot, n2_tot = self.total_shape
        self.dl1 = self.dq1[:, None] * xp.ones((1, n2_tot), dtype=dt)
        self.dl2 = self.q1 * self.dq2[None, :]

        # Exact annular-sector area: 0.5 * (r_+^2 - r_-^2) * dphi (Mignone et al. 2007)
        r_sq = self.q1_edges**2
        self.cell_volume = 0.5 * (r_sq[1:] - r_sq[:-1])[:, None] * self.dq2[None, :]

        # Exact face lengths: A1 = r_edge * dphi, A2 = dr
        self.face_area_1 = self.q1_edges[:, None] * self.dq2[None, :]
        self.face_area_2 = self.dq1[:, None] * xp.ones((1, n2_tot + 1), dtype=dt)

    def to_cartesian(self) -> tuple[Any, Any]:
        xp = self.xp
        return self.q1 * xp.cos(self.q2), self.q1 * xp.sin(self.q2)

    def to_cartesian_edges(self) -> tuple[Any, Any]:
        xp = self.xp
        r_e, phi_e = xp.meshgrid(self.q1_edges, self.q2_edges, indexing="ij")
        return r_e * xp.cos(phi_e), r_e * xp.sin(phi_e)

    def geometric_source_terms(
        self,
        rho: Any,
        v1: Any,
        v2: Any,
        pressure: Any,
        angular_momentum_mode: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        """Compute polar momentum geometric source terms (Landau & Lifshitz 1987;
        Skinner & Ostriker 2010):

        - Radial momentum:    +(rho * v_phi^2 + P) / r
        - Azimuthal momentum: -(rho * v_r * v_phi) / r   (standard mode)
                              0                          (angular momentum L = rho * r * v_phi)
        """
        self._validate_interior_arrays(rho=rho, v1=v1, v2=v2, pressure=pressure)

        xp = self.xp
        r = self.q1[self.interior]
        zeros = xp.zeros_like(rho)

        # Centrifugal acceleration + pressure hoop stress
        src_mom1 = (rho * v2**2 + pressure) / r

        if angular_momentum_mode:
            # Evolving L = rho * r * v_phi removes the azimuthal geometric source term
            # (Skinner & Ostriker 2010).
            src_mom2 = zeros
        else:
            # Evolving linear azimuthal momentum rho * v_phi
            src_mom2 = -(rho * v1 * v2) / r

        return zeros, src_mom1, src_mom2, zeros