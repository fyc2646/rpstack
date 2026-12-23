# Theory

`rpstack` solves Maxwell's equations exactly for a planar stack. It carries the surface admittance, the ratio of tangential
H to tangential E, from the substrate to the top surface. Both fields are continuous across an interface, so this one
quantity is enough. The result equals that of the transfer-matrix method.

Below, H is scaled by the vacuum impedance $Z_0$, and $\kappa = q/k_0$ with $k_0 = \omega/c$.

## Isotropic and uniaxial layers

1. Each medium has a normal wavevector, in units of $k_0$, and an admittance:

$$k_z = \sqrt{\varepsilon_x - \frac{\varepsilon_x}{\varepsilon_z}\kappa^2}, \quad \mathrm{Im} k_z \ge 0, \qquad Y_j = \frac{\varepsilon_x}{k_z}$$

2. Start with $Y$ of the substrate. Crossing a layer $j$ of thickness $d$ changes it to

$$Y \to Y_j \frac{1 - x}{1 + x}, \qquad x = \frac{Y_j - Y}{Y_j + Y} e^{2 i k_z k_0 d}$$

3. A 2D material carries the current $\sigma E$, which makes H jump:

$$Y \to Y + Z_0 \sigma$$

4. At the top, with $Y_0$ the admittance of the incidence medium,

$$r_p = \frac{Y - Y_0}{Y + Y_0}$$

Polaritons are the poles of $r_p$, where $Y + Y_0 = 0$. Loss moves the poles off the real axis, and they appear as peaks
of $\mathrm{Im} r_p$.

## In-plane anisotropy and Hall conductivity

Twisted biaxial films and Hall currents couple p and s polarization, and $Y$ becomes a 2×2 matrix. With axis 1 along
$\mathbf q$, $\mathbf E = (E_1, E_2)$ and $\mathbf J = (H_2, -H_1)$, the fields in a layer obey

$$\frac{d\mathbf E}{dz} = i P \mathbf J, \qquad \frac{d\mathbf J}{dz} = i Q \mathbf E, \qquad P = \mathrm{diag}\left(1 - \frac{\kappa^2}{\varepsilon_z}, 1\right), \qquad Q = \varepsilon_\parallel - \mathrm{diag}(0, \kappa^2)$$

where $\varepsilon_\parallel$ is the in-plane tensor rotated into this frame. The waves are $e^{\pm i K z}$ with
$K = \sqrt{PQ}$, and $Y_j = P^{-1} K$. The four steps stay the same, with matrix products.

## Why not multiply transfer matrices

A transfer matrix contains both $e^{+qd}$ and $e^{-qd}$. At large momentum or in thick films the growing term swamps the
other one and then overflows. The recursion above only contains the decaying one.

## Graphene

- **Local.** Intraband and interband Kubo conductivity at q = 0. Finite temperature averages the T = 0 result over Fermi
  energies (Maldague, *Surf. Sci.* **73**, 296 (1978)).
- **Nonlocal.** Density response of Dirac electrons (Barlas et al., *PRL* **98**, 236601 (2007)) with Mermin's
  number-conserving damping. Its thermal average is accurate to about 1 % at room temperature. About 15 times slower
  than the local model.
- **Magnetic field.** Kubo sum over transitions between Landau levels (Gusynin et al., *J. Phys.: Condens. Matter* **19**,
  026222 (2007)).

The Fermi velocity is 10⁶ m/s.

## What it leaves out

- Layers are flat, laterally uniform and local. One principal axis of each layer must be normal to the surface, so tilted
  optic axes are not covered.
- Local graphene is wrong once q approaches ω/v_F, about 0.19 nm⁻¹ at 1000 cm⁻¹. Use `local=False` there.
- In a magnetic field, graphene is local, so there are no Bernstein modes, and all Landau levels have the same width. `EF` is the
  chemical potential, which would shift with field at fixed carrier density. The number of levels grows as 1/B; below about
  0.01 T use `B=0`.
