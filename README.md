# relativistic-CFD

A modular 2D computational fluid dynamics (CFD) and general relativity (GR) simulation engine built from scratch in Python. Designed to be transparent and educational—using only `numpy`, `scipy`, and `matplotlib`—with a clean path to future GPU acceleration via `cupy`.

## Overview

This project combines two tracks into a unified sandbox for simulating fluids in curved spacetimes and strong gravitational fields:

* **2D Compressible Fluid Solver:** Finite-volume engine supporting both **Cartesian** $(x, y)$ and **Polar** $(r, \phi)$ curvilinear geometries, along with pluggable **Newtonian**, **non-Newtonian** (Power-Law, Bingham/Herschel–Bulkley), **Smagorinsky LES**, and **$\alpha$-disk** viscosity models.
* **Black Hole Dynamics:** Test-particle and null-geodesic (light ray) integrators for **Schwarzschild** and **Kerr** black holes, bridging into fluid simulations via pseudo-Newtonian potentials (Paczyński–Wiita & ABN).

## Key Features

* **Decoupled Architecture:** `Grid`, `FluidModel`, `ForceSource`, and `Integrator` modules are cleanly separated so you can swap geometries or constitutive laws without rewriting the core solver.
* **From-Scratch Numerics:** Implements Rusanov (Local Lax–Friedrichs) fluxes, slope-limited reconstruction (`minmod` / `van Leer`), explicit `RK2`/`RK3` time-stepping with dynamic CFL control, and `RK4` geodesic integration.
* **GPU-Ready Backend:** Uses an `xp` array abstraction layer (`numpy` by default, swappable to `cupy` for high-resolution runs).
* **Visualizations & Applets:** Generates animated plots (MP4/GIF) and lightweight interactive Matplotlib widget controls.

## Repository Structure

```text
relativistic-CFD/
├── src/
│   ├── backend.py          # xp = numpy / cupy switcher
│   ├── grid/               # Cartesian & Polar curvilinear grids
│   ├── fluids/             # EOS & constitutive laws (Newtonian, Power-Law, alpha-disk)
│   ├── gravity/            # Schwarzschild, Kerr, Paczyński-Wiita, ABN potentials
│   ├── solver/             # Rusanov/HLL flux, slope limiters, RK2/RK3, BCs
│   └── viz/                # Matplotlib animations, tracer particles, ray tracer
├── examples/               # Runnable scripts for each milestone
├── tests/                  # Conservation & analytical verification scripts
├── docs/                   # Detailed documentation, GIFs, and MP4s
└── ROADMAP.md              # Detailed milestone tracker

```

## Quick Start

This project uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible environment management.

```bash
# Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/relativistic-CFD.git
cd relativistic-CFD

# Create virtual environment and install dependencies from pyproject.toml / uv.lock
uv sync

# (Optional, Milestone 7) Install with NVIDIA GPU support via CuPy
# uv sync --extra gpu

```

### Dependencies

* `numpy`
* `scipy`
* `matplotlib`
* `ffmpeg` *(optional, recommended for exporting MP4 animations)*

## Showcase

*animations/viz to be added in time*

## Roadmap

Development is tracked step-by-step from a 2D Cartesian shock tube through non-Newtonian flows, GR geodesics, and 2D polar accretion disks. See **[ROADMAP.md](ROADMAP.md)** for the full checklist and verification milestones.

## License

MIT License — see [LICENSE](https://www.google.com/search?q=LICENSE) for details.