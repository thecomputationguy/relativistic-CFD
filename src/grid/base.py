# src/grid/base.py
"""Abstract base class for 2D orthogonal curvilinear finite-volume grids.

References:
    - LeVeque (2002), Finite Volume Methods for Hyperbolic Problems, CUP.
    - Toro (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, Springer.
    - Stone & Norman (1992), ApJS, 80, 753 (orthogonal curvilinear scale factors).
    - Arfken, Weber, & Harris (2013), Mathematical Methods for Physicists, Academic Press.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src import backend


class Grid(ABC):
    """Base interface for cell-centered 2D finite-volume grids.

    Follows the structured finite-volume cell and ghost-cell layout described
    in LeVeque (2002) with matrix-style indexing ("ij", NumPy documentation):
        total_shape = (n1 + 2 * ng, n2 + 2 * ng)

    Face arrays include one extra entry along their normal direction so that
    cell (i, j) always lies between face index i (i - 1/2) and i + 1 (i + 1/2):
        face_area_1.shape == (n1 + 2 * ng + 1, n2 + 2 * ng)
        face_area_2.shape == (n1 + 2 * ng, n2 + 2 * ng + 1)
    """

    def __init__(
        self,
        n1: int,
        n2: int,
        ng: int = 2,
        dtype: Any = None,
    ) -> None:
        if n1 < 1 or n2 < 1:
            raise ValueError(f"Grid dimensions must be >= 1, got n1={n1}, n2={n2}.")
        if ng < 0:
            raise ValueError(f"Number of ghost cells must be >= 0, got ng={ng}.")

        self.xp: Any = backend.xp
        self.dtype: Any = self.xp.float64 if dtype is None else dtype

        self.n1 = int(n1)
        self.n2 = int(n2)
        self.ng = int(ng)

        self.total_shape: tuple[int, int] = (
            self.n1 + 2 * self.ng,
            self.n2 + 2 * self.ng,
        )
        self.interior_shape: tuple[int, int] = (self.n1, self.n2)
        self.interior: tuple[slice, slice] = (
            slice(self.ng, self.ng + self.n1),
            slice(self.ng, self.ng + self.n2),
        )

        # Populated by subclasses inside _build_geometry()
        self.q1_edges: Any = None
        self.q2_edges: Any = None
        self.q1_centers: Any = None
        self.q2_centers: Any = None
        self.dq1: Any = None
        self.dq2: Any = None
        self.q1: Any = None
        self.q2: Any = None

        # Metric scale factors (h1, h2) for ds^2 = h1^2 dq1^2 + h2^2 dq2^2
        # (Arfken, Weber, & Harris 2013; Stone & Norman 1992).
        self.h1: Any = None
        self.h2: Any = None
        self.dl1: Any = None
        self.dl2: Any = None
        self.cell_volume: Any = None
        self.face_area_1: Any = None
        self.face_area_2: Any = None

        # Optional boolean mask for internal solid obstacles (True = solid)
        self.obstacle_mask: Any = self.xp.zeros(self.total_shape, dtype=bool)

        self._build_geometry()

    @property
    @abstractmethod
    def geometry_name(self) -> str:
        """Short identifier for this coordinate geometry (e.g., 'cartesian')."""

    @abstractmethod
    def _build_geometry(self) -> None:
        """Populate edges, centers, scale factors, face areas, and cell volumes."""

    @abstractmethod
    def to_cartesian(self) -> tuple[Any, Any]:
        """Return 2D Cartesian (X, Y) arrays at cell centers for visualization."""

    @abstractmethod
    def to_cartesian_edges(self) -> tuple[Any, Any]:
        """Return 2D Cartesian (X_edge, Y_edge) corner arrays for pcolormesh.

        Slicing [ng : ng + n1 + 1, ng : ng + n2 + 1] yields the (n1 + 1, n2 + 1)
        corner coordinates expected by Matplotlib pcolormesh(..., shading='flat').
        """

    @abstractmethod
    def geometric_source_terms(
        self,
        rho: Any,
        v1: Any,
        v2: Any,
        pressure: Any,
        angular_momentum_mode: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        """Return curvilinear geometric source terms on the interior (n1, n2).

        Inputs are interior primitive arrays of shape (n1, n2).
        Returns:
            (src_rho, src_mom1, src_mom2, src_energy)
        """

    def _validate_interior_arrays(self, **arrays: Any) -> None:
        """Validate that all named arrays match self.interior_shape."""
        for name, arr in arrays.items():
            if arr.shape != self.interior_shape:
                raise ValueError(
                    f"Expected '{name}' to have interior shape "
                    f"{self.interior_shape}, got {arr.shape}."
                )

    def flux_divergence(self, f1: Any, f2: Any) -> Any:
        """Compute discrete finite-volume flux divergence on active interior cells.

        Implements the midpoint-rule Gauss divergence balance (Toro 2009;
        LeVeque 2002; Ferziger, Peric, & Street 2020):
            div(F)_{i,j} = (1 / V_{i,j}) * [
                (f1_{i+1/2,j} * A1_{i+1/2,j} - f1_{i-1/2,j} * A1_{i-1/2,j})
              + (f2_{i,j+1/2} * A2_{i,j+1/2} - f2_{i,j-1/2} * A2_{i,j-1/2})
            ]

        Accepts either 2D arrays (one variable) or batched N-D arrays sharing
        the same leading shape:
            f1 shape: (..., n1 + 1, n2)  -- fluxes on interior-bounding dir-1 faces
            f2 shape: (..., n1, n2 + 1)  -- fluxes on interior-bounding dir-2 faces
        """
        if f1.shape[-2:] != (self.n1 + 1, self.n2):
            raise ValueError(
                f"Expected f1 trailing shape ({self.n1 + 1}, {self.n2}), got {f1.shape[-2:]}."
            )
        if f2.shape[-2:] != (self.n1, self.n2 + 1):
            raise ValueError(
                f"Expected f2 trailing shape ({self.n1}, {self.n2 + 1}), got {f2.shape[-2:]}."
            )
        if f1.shape[:-2] != f2.shape[:-2]:
            raise ValueError(
                f"Leading batch shapes of f1 {f1.shape[:-2]} and f2 {f2.shape[:-2]} must match."
            )

        ng = self.ng
        s1, s2 = self.interior
        a1 = self.face_area_1[ng : ng + self.n1 + 1, s2]
        a2 = self.face_area_2[s1, ng : ng + self.n2 + 1]
        vol = self.cell_volume[s1, s2]

        div1 = (f1[..., 1:, :] * a1[1:, :] - f1[..., :-1, :] * a1[:-1, :]) / vol
        div2 = (f2[..., :, 1:] * a2[:, 1:] - f2[..., :, :-1] * a2[:, :-1]) / vol
        return div1 + div2

    def set_obstacle_mask(self, mask: Any) -> None:
        """Set a boolean mask marking internal solid cells (True = solid)."""
        mask_arr = self.xp.asarray(mask, dtype=bool)
        if mask_arr.shape != self.total_shape:
            raise ValueError(
                f"Expected obstacle mask shape {self.total_shape}, got {mask_arr.shape}."
            )
        self.obstacle_mask = mask_arr