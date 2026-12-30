# src/grid/base.py
"""Abstract base class for 2D orthogonal curvilinear finite-volume grids."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src import backend


class Grid(ABC):
    """Base interface for cell-centered 2D finite-volume grids.

    All 2D cell arrays use indexing='ij' with shape:
        total_shape = (n1 + 2 * ng, n2 + 2 * ng)

    Face arrays include one extra entry along their normal direction:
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
        """Return 2D Cartesian (X_edge, Y_edge) corner arrays for pcolormesh."""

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

    def flux_divergence(self, f1: Any, f2: Any) -> Any:
        """Compute exact finite-volume divergence on the active interior cells.

        Accepts either 2D arrays (one variable) or 3D arrays (leading var axis):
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