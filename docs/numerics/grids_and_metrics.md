# Grids & Curvilinear Metrics

`relativistic-CFD` uses a single finite-volume divergence operator to evolve conservation laws on both flat **Cartesian** domains $(x, y)$ and curved **Polar** domains $(r, \phi)$ around a black hole [1, 3, 4]. This document derives the cell anatomy, scalar finite-volume balance, orthogonal curvilinear metrics, polar geometric source terms, and verification tests implemented in `src/grid/`.

---

## 1. Cell Anatomy, Indexing, and Ghost Cells

A 2D domain parameterized by coordinates $(q_1, q_2)$ is partitioned by 1D arrays of cell edges (`q1_edges`, `q2_edges`) into structured quadrilateral **control volumes** (cells) [1, 8]:

$$C_{i,j} = \left[q_{1;\,i-\frac{1}{2}},\; q_{1;\,i+\frac{1}{2}}\right] \times \left[q_{2;\,j-\frac{1}{2}},\; q_{2;\,j+\frac{1}{2}}\right]$$

* **Array indexing (`indexing="ij"`):** Following NumPy's matrix-style indexing convention [9], cell `(i, j)` corresponds directly to `arr[i, j]`: incrementing `i` moves forward along $+q_1$ ($+x$ or $+r$), and incrementing `j` moves forward along $+q_2$ ($+y$ or $+\phi$).
* **Half-integer face notation:** Cell-averaged quantities live at integer centers $(i, j)$, faces lie at $(i \pm \frac{1}{2}, j)$ and $(i, j \pm \frac{1}{2})$, and corner vertices lie at $(i \pm \frac{1}{2}, j \pm \frac{1}{2})$ [1, 2].
* **Ghost-cell collar:** Active interior cells of shape `(n1, n2)` are surrounded on every side by `ng` ghost cells (default `ng = 2` for second-order slope-limited schemes), producing total array shape `(n1 + 2 * ng, n2 + 2 * ng)` [1]. Ghost cells enforce boundary conditions without branching inside the interior flux loop.
* **Face array indexing:** Because $N$ cells share $N + 1$ walls, `face_area_1` has shape `(n1 + 2 * ng + 1, n2 + 2 * ng)` and `face_area_2` has shape `(n1 + 2 * ng, n2 + 2 * ng + 1)`. Cell `(i, j)` always sits between face indices `i` ($i - \frac{1}{2}$) and `i + 1` ($i + \frac{1}{2}$) along axis 0, and `j` ($j - \frac{1}{2}$) and `j + 1` ($j + \frac{1}{2}$) along axis 1.

---

## 2. Derivation of the Scalar Finite-Volume Conservation Law

Start from a general conservation law for a scalar density $u(q_1, q_2, t)$ with physical flux vector $\mathbf{F} = F_1\,\hat{e}_1 + F_2\,\hat{e}_2$ and volumetric source density $s$ [1, 2]:

$$\frac{\partial u}{\partial t} + \nabla \cdot \mathbf{F} = s$$

1. **Integrate over a stationary cell $C_{i,j}$** (assuming unit depth in the third dimension, so 2D area serves as volume $V_{i,j} = \iint_{C_{i,j}} dV$):
   $$\frac{d}{dt}\iint_{C_{i,j}} u\,dV + \iint_{C_{i,j}} (\nabla \cdot \mathbf{F})\,dV = \iint_{C_{i,j}} s\,dV$$

2. **Introduce cell averages** $\bar{u}_{i,j} \equiv \frac{1}{V_{i,j}}\iint_{C_{i,j}} u\,dV$ and $\bar{s}_{i,j} \equiv \frac{1}{V_{i,j}}\iint_{C_{i,j}} s\,dV$, and apply the **Gauss divergence theorem** to convert the volume integral to a boundary integral with outward unit normal $\hat{n}$ [1, 2, 6]:
   $$\frac{d\bar{u}_{i,j}}{dt} + \frac{1}{V_{i,j}}\oint_{\partial C_{i,j}} \mathbf{F} \cdot \hat{n}\,dA = \bar{s}_{i,j}$$

3. **Split $\partial C_{i,j}$ into the four orthogonal faces** ($\hat{n} = \pm\hat{e}_1$ on direction-1 faces, $\hat{n} = \pm\hat{e}_2$ on direction-2 faces) [2, 8]:
   $$\frac{d\bar{u}_{i,j}}{dt} + \frac{1}{V_{i,j}}\left[\int_{i+\frac{1}{2},j} F_1\,dA_1 - \int_{i-\frac{1}{2},j} F_1\,dA_1 + \int_{i,j+\frac{1}{2}} F_2\,dA_2 - \int_{i,j-\frac{1}{2}} F_2\,dA_2\right] = \bar{s}_{i,j}$$

4. **Apply the face midpoint rule** with numerical flux $\hat{F}$ (second-order accurate for smooth solutions [8]):
   $$\frac{d\bar{u}_{i,j}}{dt} = -\frac{1}{V_{i,j}}\Big[\left(\hat{F}_{1;\,i+\frac{1}{2},j} A_{1;\,i+\frac{1}{2},j} - \hat{F}_{1;\,i-\frac{1}{2},j} A_{1;\,i-\frac{1}{2},j}\right) + \left(\hat{F}_{2;\,i,j+\frac{1}{2}} A_{2;\,i,j+\frac{1}{2}} - \hat{F}_{2;\,i,j-\frac{1}{2}} A_{2;\,i,j-\frac{1}{2}}\right)\Big] + \bar{s}_{i,j}$$

This formula is implemented verbatim in `Grid.flux_divergence(f1, f2)`.

### Discrete Conservation (Telescoping Property)
Multiplying by $V_{i,j}$ (with $s = 0$) and summing over all active interior cells cancels every shared interior face flux $\hat{F} A$ identically, because the flux leaving cell $(i, j)$ equals the flux entering its neighbor [1]. Consequently, the domain integral $\sum_{i,j} V_{i,j}\bar{u}_{i,j}$ changes solely by the net flux through the outer boundary (up to floating-point rounding).

---

## 3. Orthogonal Curvilinear Coordinates & Scale Factors

Given a smooth orthogonal mapping $\mathbf{x}(q_1, q_2)$ with $\partial_{q_1}\mathbf{x} \cdot \partial_{q_2}\mathbf{x} = 0$, the **scale factors** and local orthonormal basis vectors are [3, 6]:

$$h_k \equiv \left\Vert{}\frac{\partial \mathbf{x}}{\partial q_k}\right\Vert{}, \qquad \hat{e}_k \equiv \frac{1}{h_k}\frac{\partial \mathbf{x}}{\partial q_k}, \qquad ds^2 = h_1^2\,dq_1^2 + h_2^2\,dq_2^2$$

Differential edge lengths and the 2D area element ($h_3 = 1$) are $dl_1 = h_1\,dq_1$, $dl_2 = h_2\,dq_2$, and $dV = h_1 h_2\,dq_1\,dq_2$, giving the curvilinear divergence [3, 6]:

$$\nabla \cdot \mathbf{F} = \frac{1}{h_1 h_2}\left[\frac{\partial(h_2 F_1)}{\partial q_1} + \frac{\partial(h_1 F_2)}{\partial q_2}\right]$$

| Quantity | Cartesian $(x, y)$ [1, 6] | Polar $(r, \phi)$ [3, 4, 6] |
| :--- | :--- | :--- |
| Scale factors $(h_1, h_2)$ | $(1, 1)$ | $(1, r)$ |
| Coordinate widths $(\Delta q_1, \Delta q_2)$ | $(\Delta x_i, \Delta y_j)$ | $(\Delta r_i, \Delta\phi_j)$ |
| Physical widths $(\Delta l_1, \Delta l_2)$ | $(\Delta x_i, \Delta y_j)$ | $(\Delta r_i,\; r_{\text{mid},i}\,\Delta\phi_j)$ |
| Exact cell volume $V_{i,j}$ | $\Delta x_i\,\Delta y_j$ | $\frac{1}{2}(r_{i+1/2}^2 - r_{i-1/2}^2)\,\Delta\phi_j = r_{\text{mid},i}\,\Delta r_i\,\Delta\phi_j$ |
| Face area $A_{1;\,i+1/2,j}$ | $\Delta y_j$ | $r_{i+1/2}\,\Delta\phi_j$ |
| Face area $A_{2;\,i,j+1/2}$ | $\Delta x_i$ | $\Delta r_i$ |

---

## 4. Exact Polar Geometry, `r_mid`, and Logarithmic Spacing

### Annular-Sector Volume & Hydrostatic Balance
Integrating $r\,dr\,d\phi$ over $[r_{i-1/2}, r_{i+1/2}] \times [\phi_{j-1/2}, \phi_{j+1/2}]$ gives the exact annular-sector area [4]:

$$V_{i,j} = \frac{1}{2}\left(r_{i+1/2}^2 - r_{i-1/2}^2\right)\Delta\phi_j = r_{\text{mid},i}\,\Delta r_i\,\Delta\phi_j, \qquad r_{\text{mid},i} = \frac{r_{i-1/2} + r_{i+1/2}}{2}$$

For a static fluid with uniform pressure $P = P_0$ and $\mathbf{v} = \mathbf{0}$, the discrete radial pressure flux divergence is [5]:

$$\frac{P_0 A_{1;\,i+1/2,j} - P_0 A_{1;\,i-1/2,j}}{V_{i,j}} = \frac{P_0 (r_{i+1/2} - r_{i-1/2})\,\Delta\phi_j}{\frac{1}{2}(r_{i+1/2}^2 - r_{i-1/2}^2)\,\Delta\phi_j} = \frac{P_0}{r_{\text{mid},i}}$$

Using the **arithmetic midpoint** $r_{\text{mid},i}$ as the cell center matches the radial geometric source term $+P_0 / r_{\text{mid},i}$ identically to floating-point precision. By contrast, substituting the geometric area centroid $r_c = \frac{2}{3}\frac{r_+^3 - r_-^3}{r_+^2 - r_-^2}$ leaves an $O(\Delta r^2 / r^2)$ imbalance unless the source discretization is modified accordingly [5].

### Logarithmic Radial Spacing (`log_radial=True`)
Accretion disks span wide radial ranges with the steepest gradients near the inner edge. Uniform spacing in $\ln r$ [4]:

$$\Delta(\ln r) = \frac{\ln(r_{\max} / r_{\min})}{N_r}, \qquad r_k = r_{\min}\exp\!\big(k\,\Delta(\ln r)\big)$$

for edge index $k = -n_g, \dots, N_r + n_g$ keeps the relative resolution $\Delta r / r$ constant across the disk and ensures strictly positive radii for all inner ghost cells ($k < 0$).

---

## 5. Curvilinear Geometric Source Terms

In **Cartesian** coordinates, $\hat{x}$ and $\hat{y}$ are constant, so all geometric source terms vanish [6].

In **Polar** coordinates, the orthonormal basis rotates with $\phi$ ($\partial_\phi \hat{r} = +\hat{\phi}$ and $\partial_\phi \hat{\phi} = -\hat{r}$) [6]. Taking the divergence of the inviscid momentum flux tensor $\mathbf{T} = \rho\mathbf{v}\otimes\mathbf{v} + P\mathbf{I}$ [7] yields extra non-divergence terms [5, 7]:

$$\frac{\partial (\rho v_r)}{\partial t} + \frac{1}{r}\frac{\partial\left(r(\rho v_r^2 + P)\right)}{\partial r} + \frac{1}{r}\frac{\partial(\rho v_r v_\phi)}{\partial \phi} = +\frac{\rho v_\phi^2 + P}{r}$$

$$\frac{\partial (\rho v_\phi)}{\partial t} + \frac{1}{r}\frac{\partial(r\rho v_r v_\phi)}{\partial r} + \frac{1}{r}\frac{\partial(\rho v_\phi^2 + P)}{\partial \phi} = -\frac{\rho v_r v_\phi}{r}$$

Multiplying the azimuthal equation by $r$ and evolving **angular momentum density** $L = \rho r v_\phi$ (`angular_momentum_mode=True`) eliminates the azimuthal geometric source term [5]:

$$\frac{\partial L}{\partial t} + \frac{1}{r}\frac{\partial(r v_r L)}{\partial r} + \frac{1}{r}\frac{\partial(v_\phi L + r P)}{\partial \phi} = 0$$

---

## 6. Visualization Corner Convention

`to_cartesian_edges()` returns arrays of shape `(n1 + 2 * ng + 1, n2 + 2 * ng + 1)`. Slicing `[ng : ng + n1 + 1, ng : ng + n2 + 1]` yields the `(n1 + 1, n2 + 1)` corner grid matching Matplotlib's `pcolormesh(..., shading="flat")` interface for cell-centered data of shape `(n1, n2)` [10]:

```python
from src import backend
from src.grid import PolarGrid

pg = PolarGrid(nr=64, nphi=128, r_min=1.5, r_max=20.0, log_radial=True)
xe, ye = pg.to_cartesian_edges()
s1 = slice(pg.ng, pg.ng + pg.nr + 1)
s2 = slice(pg.ng, pg.ng + pg.nphi + 1)
# ax.pcolormesh(backend.to_cpu(xe[s1, s2]), backend.to_cpu(ye[s1, s2]), backend.to_cpu(field))
```

---

## 7. Verification (`tests/test_grid.py`)

Automated checks run via `uv run python -m pytest tests/test_grid.py -v` [11]:

| Category | What Is Verified |
| :--- | :--- |
| Interface & validation | Abstract base enforcement, constructor bounds (`n1, n2, ng, x, y, r, phi`), non-positive uniform ghost-radius guard |
| Layout & backend | `total_shape`, `interior`, face shapes, `ng = 0`, `dtype` propagation (`float32`), `xp` binding |
| Coordinate geometry | Scale factors $(h_1, h_2)$, exact Cartesian & annular-sector areas (full & partial), `dr / r = const` for log grids, `(X, Y) <-> (r, phi)` round-trip, chord orthogonality, corner slicing |
| Flux divergence & conservation | Exact analytical divergence (linear Cartesian; $(ar + b/r, c\phi)$ Polar), telescoping boundary balance for random fluxes, periodic zero-net-flux conservation, batched 3D arrays, shape errors |
| Source terms & equilibrium | Zero Cartesian sources, Polar standard vs. `angular_momentum_mode`, exact hydrostatic cancellation with `r_mid` (contrasted against centroid `r_c`), circular centrifugal balance, all-argument shape validation |
| Obstacle mask | Default `bool` all-`False` mask, NumPy & Python-list assignment, shape validation |

---

## References

1. **LeVeque, R. J. (2002).** *Finite Volume Methods for Hyperbolic Problems*. Cambridge University Press.
2. **Toro, E. F. (2009).** *Riemann Solvers and Numerical Methods for Fluid Dynamics: A Practical Introduction* (3rd ed.). Springer.
3. **Stone, J. M., & Norman, M. L. (1992).** "ZEUS-2D: A Radiation Magnetohydrodynamics Code for Astrophysical Flows in Two Space Dimensions. I. The Hydrodynamic Algorithms and Tests." *The Astrophysical Journal Supplement Series*, 80, 753.
4. **Mignone, A., Bodo, G., Massaglia, S., Matsakos, T., Tesileanu, O., Zanni, C., & Ferrari, A. (2007).** "PLUTO: A Numerical Code for Computational Astrophysics." *The Astrophysical Journal Supplement Series*, 170, 228.
5. **Skinner, M. A., & Ostriker, E. C. (2010).** "The Athena Astrophysical Magnetohydrodynamics Code in Cylindrical Geometry." *The Astrophysical Journal Supplement Series*, 188, 290.
6. **Arfken, G. B., Weber, H. J., & Harris, F. E. (2013).** *Mathematical Methods for Physicists: A Comprehensive Guide* (7th ed.). Academic Press.
7. **Landau, L. D., & Lifshitz, E. M. (1987).** *Fluid Mechanics* (2nd ed., Course of Theoretical Physics, Vol. 6). Pergamon Press.
8. **Ferziger, J. H., Perić, M., & Street, R. L. (2020).** *Computational Methods for Fluid Dynamics* (4th ed.). Springer.
9. **NumPy Developers.** *NumPy API Reference* (`numpy.meshgrid`, `indexing="ij"`).
10. **Matplotlib Development Team.** *Matplotlib API Reference* (`Axes.pcolormesh`, `shading="flat"`).
11. **pytest Development Team.** *pytest Documentation*.