# relativistic-CFD Roadmap

A modular 2D computational fluid dynamics (CFD) and general relativity (GR) simulation engine built from scratch in Python (`numpy`, `scipy`, `matplotlib`) with future `cupy` GPU support via an `xp` array backend.

---

## Milestone 0: Project Scaffolding & Architecture
- [ ] Initialize repository, virtual environment, and `requirements.txt` (`numpy`, `scipy`, `matplotlib`).
- [ ] Create `backend.py` with an `xp` abstraction layer (defaulting to `numpy`, ready for `cupy` later).
- [ ] Define base interfaces/abstract classes for `Grid`, `FluidModel`, `ForceSource`, and `BoundaryCondition`.
- [ ] Set up a lightweight animation/frame-saving utility in `viz/` (MP4/GIF export via `matplotlib.animation`).

## Milestone 1: 2D Cartesian Compressible Fluid Solver
- [ ] Implement 2D Cartesian `Grid` (uniform spacing, scale factors `h1=1, h2=1`, cell areas/volumes).
- [ ] Implement conserved-to-primitive variable conversions ($\rho, \rho u, \rho v, E \leftrightarrow \rho, u, v, P$).
- [ ] Add Equations of State: Isothermal ($P = c_s^2 \rho$) and Adiabatic/Polytropic ($P = (\gamma - 1)e$).
- [ ] Implement `Rusanov` (Local Lax–Friedrichs) Riemann flux solver (1st-order piecewise constant).
- [ ] Implement `RK2` (midpoint) time integrator with dynamic `CFL` timestepping.
- [ ] Add basic boundary conditions: `periodic`, `outflow`, `inflow`, `free-slip`, and `no-slip`.
- [ ] **Verification:** Run a 1D/2D Sod shock tube and a 2D Kelvin–Helmholtz instability; verify mass conservation.

## Milestone 2: Higher-Order Numerics, Viscosity & Obstacles
- [ ] Upgrade spatial reconstruction to 2nd-order piecewise linear with slope limiters (`minmod` / `van Leer`).
- [ ] Implement velocity gradient and strain-rate tensor magnitude ($\dot{\gamma}$) calculation.
- [ ] Add Newtonian viscosity ($\mu = \mu_0$) and explicit viscous stress fluxes (with `mu_max` stability cap).
- [ ] Implement boolean solid obstacle masks inside the Cartesian grid.
- [ ] **Verification:** Simulate flow past a circular cylinder and capture a Kármán vortex street with passive tracer dye/particles.

## Milestone 3: Non-Newtonian Fluids & Turbulence Models
- [ ] Implement Power-Law (Ostwald–de Waele) fluid model ($\mu = K \dot{\gamma}^{n-1}$ with floor clamping).
- [ ] Implement Bingham Plastic / Herschel–Bulkley yield-stress model (Papanastasiou regularization).
- [ ] Implement Smagorinsky LES algebraic eddy viscosity model ($\mu_{\text{turb}} = \rho (C_s \Delta)^2 \dot{\gamma}$).
- [ ] **Verification:** Compare Poiseuille channel flow velocity profiles (Newtonian vs. shear-thinning vs. shear-thickening).

## Milestone 4: General Relativity — Test Particles & Geodesics
*(Can be developed in parallel with Milestones 1–3)*
- [ ] Implement 4th-order Runge–Kutta (`RK4`) ODE integrator for particle trajectories.
- [ ] Simulate Schwarzschild geodesics: effective potential plots, circular/precessing orbits, and plunging trajectories.
- [ ] Switch to Painlevé–Gullstrand or Eddington–Finkelstein coordinates to smoothly cross the event horizon ($r = 2M$).
- [ ] Implement Kerr black hole geodesics in Boyer–Lindquist coordinates to visualize frame-dragging and the ergosphere.
- [ ] **Visual Milestone:** Build a 2D null-geodesic (light ray) tracer to visualize gravitational lensing around a Schwarzschild black hole.

## Milestone 5: 2D Polar Grid & Accretion Disk Physics
- [ ] Implement 2D Polar `Grid` $(r, \phi)$ with scale factors `h1=1, h2=r` and optional logarithmic radial spacing ($\Delta r \propto r$).
- [ ] Add curvilinear geometric source term ($\frac{\rho v_\phi^2 + P}{r}$) to radial momentum.
- [ ] Evolve angular momentum density ($\Sigma r v_\phi$) directly for improved conservation.
- [ ] Implement `diode` inner boundary condition ($v_r \le 0$) to represent the event horizon.
- [ ] Implement `ForceSource` for Paczyński–Wiita pseudo-Newtonian gravity ($g_r = -GM / (r - r_s)^2$).
- [ ] Add Shakura–Sunyaev $\alpha$-disk viscosity ($\nu = \alpha c_s H$).
- [ ] **Verification:** Verify inviscid Keplerian ring equilibrium ($\alpha = 0$), then turn on $\alpha > 0$ to watch the ring spread and accrete across the ISCO ($r = 3r_s$).

## Milestone 6: Kerr Upgrade, Interactive Applets & Polish
- [ ] Add Artemova–Björnsson–Novikov (ABN) pseudo-Newtonian force to simulate spinning Kerr accretion disks.
- [ ] Introduce density perturbations / secondary orbiting mass to trigger spiral density waves.
- [ ] Connect the Milestone 4 null-geodesic ray tracer to the 2D accretion disk output for lensed visualization.
- [ ] Build lightweight interactive Matplotlib widget applets (sliders for $\alpha$, viscosity, spin parameter $a$, and fluid power-law index $n$).

## Milestone 7: Performance & GPU Acceleration (Future)
- [ ] Profile CPU bottlenecks (flux loops, gradient calculations, ray tracing).
- [ ] Swap `xp` backend from `numpy` to `cupy` for high-resolution ($512^2$–$1024^2$) runs.
- [ ] Evaluate semi-implicit or super-time-stepping (RKL) for stiff non-Newtonian viscous regimes.