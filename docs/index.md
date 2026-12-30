# relativistic-CFD Documentation

This documentation covers the underlying physics, mathematical derivations, and numerical methods implemented in `relativistic-CFD`.

## Theory & Physical Models
* [2D Compressible Navier–Stokes](theory/navier_stokes.md) — Conservative formulation and equations of state.
* [Non-Newtonian Fluids](theory/non_newtonian.md) — Strain-rate tensor, Power-Law, and yield-stress models.
* [Turbulence & Disk Viscosity](theory/turbulence.md) — Smagorinsky LES and Shakura–Sunyaev $\alpha$-disk.
* [General Relativity & Potentials](theory/general_relativity.md) — Schwarzschild/Kerr geodesics and pseudo-Newtonian approximations.

## Computational Methods
* [Grids & Curvilinear Metrics](numerics/grids_and_metrics.md) — Unified Cartesian $(x, y)$ and Polar $(r, \phi)$ scale factors.
* [Finite Volume Schemes](numerics/finite_volume.md) — Rusanov/HLL fluxes and slope-limited reconstruction.
* [Time Integration & Stability](numerics/time_integration.md) — Explicit Runge–Kutta methods and CFL/viscous limits.
* [Boundary Conditions](numerics/boundary_conditions.md) — Ghost-cell handling, solid masks, and the horizon diode BC.