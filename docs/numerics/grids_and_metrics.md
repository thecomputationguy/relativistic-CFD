# Grids & Curvilinear Metrics

`relativistic-CFD` uses a single finite-volume divergence loop to evolve fluid equations on both flat **Cartesian** domains $(x, y)$ and curved **Polar** domains $(r, \phi)$ around a black hole. This page derives the orthogonal curvilinear geometry, exact cell metrics, ghost-cell layout, and geometric source terms implemented in `src/grid/`.

---

## 1. Orthogonal Curvilinear Framework

A 2D orthogonal coordinate system $(q_1, q_2)$ is defined by its **scale factors** $(h_1, h_2)$ in the line element:

$$ds^2 = h_1^2 \, dq_1^2 + h_2^2 \, dq_2^2$$

Taking unit depth in the third direction ($h_3 = 1$, corresponding either to a 2D planar slice or a vertically integrated surface density $\Sigma$), the differential cell area ("volume") and face lengths ("areas") are:

$$dV = h_1 h_2 \, dq_1 \, dq_2, \qquad dA_1 = h_2 \, dq_2, \qquad dA_2 = h_1 \, dq_1$$

For any conserved quantity $U$ with physical flux vector $\mathbf{F} = (F_1, F_2)$, integrating the conservation law $\partial_t U + \nabla \cdot \mathbf{F} = S$ over cell $(i, j)$ and applying the divergence theorem gives:

$$\frac{d U_{i,j}}{dt} + \frac{1}{V_{i,j}} \Big( F_{1; i+\frac{1}{2}, j} A_{1; i+\frac{1}{2}, j} - F_{1; i-\frac{1}{2}, j} A_{1; i-\frac{1}{2}, j} + F_{2; i, j+\frac{1}{2}} A_{2; i, j+\frac{1}{2}} - F_{2; i, j-\frac{1}{2}} A_{2; i, j-\frac{1}{2}} \Big) = S_{i,j}$$

Because `face_area_1`, `face_area_2`, and `cell_volume` are precomputed inside each `Grid` subclass, `Grid.flux_divergence(f1, f2)` stays identical across coordinate systems.

---

## 2. Geometry Comparison

| Property | Cartesian $(x, y)$ | Polar $(r, \phi)$ |
| :--- | :--- | :--- |
| Coordinates $(q_1, q_2)$ | $(x, y)$ | $(r, \phi)$ |
| Scale factors $(h_1, h_2)$ | $(1, 1)$ | $(1, r)$ |
| Coordinate widths $(\Delta q_1, \Delta q_2)$ | $(\Delta x_i, \Delta y_j)$ | $(\Delta r_i, \Delta \phi_j)$ |
| Physical widths $(\Delta l_1, \Delta l_2)$ | $(\Delta x_i, \Delta y_j)$ | $(\Delta r_i, \, r_{\text{mid}, i}\,\Delta\phi_j)$ |
| Exact cell volume $V_{i,j}$ | $\Delta x_i \, \Delta y_j$ | $\frac{1}{2}(r_{i+1/2}^2 - r_{i-1/2}^2)\,\Delta\phi_j$ |
| Face area $A_{1; i+1/2, j}$ | $\Delta y_j$ | $r_{i+1/2}\,\Delta\phi_j$ |
| Face area $A_{2; i, j+1/2}$ | $\Delta x_i$ | $\Delta r_i$ |

---

## 3. Exact Polar Finite-Volume Geometry & Pressure Balance

For an annular sector spanning $[r_{i-1/2}, r_{i+1/2}] \times [\phi_{j-1/2}, \phi_{j+1/2}]$, the exact area integral is:

$$V_{i,j} = \int_{\phi_{j-1/2}}^{\phi_{j+1/2}} \int_{r_{i-1/2}}^{r_{i+1/2}} r \, dr \, d\phi = \frac{1}{2}\left(r_{i+1/2}^2 - r_{i-1/2}^2\right)\Delta\phi_j$$

Notice that factoring the difference of squares gives:

$$\frac{1}{2}\left(r_+^2 - r_-^2\right) = \left(\frac{r_+ + r_-}{2}\right)(r_+ - r_-) = r_{\text{mid}}\,\Delta r$$

### Why `r_mid` Matters (Hydrostatic Preservation)
Consider a static fluid with uniform pressure $P = P_0$ and velocity $\mathbf{v} = \mathbf{0}$. The radial pressure flux divergence across cell $(i, j)$ is:

$$\frac{P_0 A_{1; i+1/2, j} - P_0 A_{1; i-1/2, j}}{V_{i,j}} = \frac{P_0 (r_+ - r_-)\Delta\phi_j}{\frac{1}{2}(r_+^2 - r_-^2)\Delta\phi_j} = \frac{P_0}{r_{\text{mid}, i}}$$

Choosing the arithmetic midpoint $r_{\text{mid}, i} = \frac{1}{2}(r_{i-1/2} + r_{i+1/2})$ as the cell center guarantees that this term cancels the radial geometric pressure source $+P_0 / r_{\text{mid}, i}$ to machine precision, preventing spurious radial drift near the black hole.

---

## 4. Logarithmic Radial Spacing

Accretion disks span a wide dynamic range of radii (e.g., $r_{\text{in}} \approx 1.5\,r_s$ to $r_{\text{out}} \approx 20\text{–}50\,r_s$), with the shortest dynamical timescales occurring near the inner edge. When `log_radial=True`, cell edges are spaced uniformly in $\ln r$:

$$\Delta(\ln r) = \frac{\ln(r_{\max} / r_{\min})}{N_r}, \qquad r_{k} = r_{\min} \exp\!\big(k\,\Delta(\ln r)\big)$$

for edge index $k = -n_g, \dots, N_r + n_g$. This provides:

* Constant relative resolution $\Delta r / r = \text{const}$ across the entire disk.
* Roughly square cell aspect ratios when $N_\phi \approx (\phi_{\max} - \phi_{\min}) / \Delta(\ln r)$.
* Strictly positive radii for all inner ghost cells ($k < 0$), avoiding negative-radius errors even when $r_{\min}$ is small.

---

## 5. Curvilinear Geometric Source Terms

In **Cartesian** coordinates, basis vectors are constant, so all geometric source terms are zero.

In **Polar** coordinates, the unit vectors $\hat{r}(\phi)$ and $\hat{\phi}(\phi)$ rotate with $\phi$. Writing the 2D compressible Euler equations in conservative divergence form yields:

$$\frac{\partial \rho}{\partial t} + \frac{1}{r}\frac{\partial (r \rho v_r)}{\partial r} + \frac{1}{r}\frac{\partial (\rho v_\phi)}{\partial \phi} = 0$$

$$\frac{\partial (\rho v_r)}{\partial t} + \frac{1}{r}\frac{\partial \left(r (\rho v_r^2 + P)\right)}{\partial r} + \frac{1}{r}\frac{\partial (\rho v_r v_\phi)}{\partial \phi} = +\frac{\rho v_\phi^2 + P}{r}$$

$$\frac{\partial (\rho v_\phi)}{\partial t} + \frac{1}{r}\frac{\partial (r \rho v_r v_\phi)}{\partial r} + \frac{1}{r}\frac{\partial (\rho v_\phi^2 + P)}{\partial \phi} = -\frac{\rho v_r v_\phi}{r}$$

$$\frac{\partial E}{\partial t} + \frac{1}{r}\frac{\partial \left(r (E + P) v_r\right)}{\partial r} + \frac{1}{r}\frac{\partial \left((E + P) v_\phi\right)}{\partial \phi} = 0$$

### Angular Momentum Formulation (`angular_momentum_mode=True`)
When simulating accretion disks, conserving angular momentum accurately prevents artificial inward spiraling. Multiplying the azimuthal momentum equation by $r$ and evolving angular momentum density $L = \rho r v_\phi$ eliminates the azimuthal geometric source term completely:

$$\frac{\partial L}{\partial t} + \frac{1}{r}\frac{\partial \left(r v_r L\right)}{\partial r} + \frac{1}{r}\frac{\partial \left(v_\phi L + r P\right)}{\partial \phi} = 0$$

In `PolarGrid.geometric_source_terms(..., angular_momentum_mode=True)`, `src_mom2` is returned as zero.

---

## 6. Memory Layout & Ghost Cells

Every grid with active dimensions `(n1, n2)` and `ng` ghost cells per side (default `ng = 2` to support 2nd-order slope-limited reconstruction) allocates:

* **Cell arrays:** `(n1 + 2 * ng, n2 + 2 * ng)` with `indexing="ij"`.
* **Active interior slice:** `grid.interior == (slice(ng, ng + n1), slice(ng, ng + n2))`.
* **Direction-1 face arrays (`face_area_1`):** `(n1 + 2 * ng + 1, n2 + 2 * ng)`.
* **Direction-2 face arrays (`face_area_2`):** `(n1 + 2 * ng, n2 + 2 * ng + 1)`.
* **Obstacle mask (`obstacle_mask`):** Boolean array of `total_shape`, where `True` marks solid cells excluded from fluid updates.

Because `Grid` stores `self.xp = backend.xp` at instantiation, all metric arrays automatically reside on either CPU (`numpy`) or GPU (`cupy`).

---

## 7. Visualization Helpers

For plotting polar simulations with Matplotlib's `pcolormesh`, cell-corner arrays must have shape `(n1 + 1, n2 + 1)` to match interior data of shape `(n1, n2)`:

```python
from src import backend
from src.grid import PolarGrid

pg = PolarGrid(nr=64, nphi=128, r_min=1.5, r_max=20.0, log_radial=True)
x_e, y_e = pg.to_cartesian_edges()
s1 = slice(pg.ng, pg.ng + pg.nr + 1)
s2 = slice(pg.ng, pg.ng + pg.nphi + 1)

# ax.pcolormesh(backend.to_cpu(x_e[s1, s2]), backend.to_cpu(y_e[s1, s2]), backend.to_cpu(field))
```