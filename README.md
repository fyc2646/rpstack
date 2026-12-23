# rpstack

[![tests](https://github.com/fyc2646/rpstack/actions/workflows/tests.yml/badge.svg)](https://github.com/fyc2646/rpstack/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
[![MIT license](https://img.shields.io/badge/license-MIT-97ca00)](LICENSE)

**Reflection coefficient r_p(ω, q) of stacks of anisotropic layers and 2D materials.** Im r_p shows the
polaritons a stack supports: plasmons in graphene, hyperbolic phonon polaritons in hBN and α-MoO₃, and
their hybrids.

![Im r_p of graphene on hBN, of an α-MoO₃ film and of two twisted α-MoO₃ films](assets/gallery.png)

*Drawn by [`examples/gallery.py`](examples/gallery.py).*

## Install

```bash
pip install "rpstack[plot] @ git+https://github.com/fyc2646/rpstack"
```

It needs Python 3.10+ and NumPy. Matplotlib is only used by the two plot functions.

## Quick start

```python
import numpy as np
from rpstack import Layer, Stack, graphene, hbn, sio2, plot_dispersion

stack = Stack([graphene(EF=0.4), Layer(hbn, 30)], substrate=sio2)  # top to bottom, nm

nu = np.linspace(700, 1700, 800)     # cm^-1
q = np.linspace(1e-3, 0.12, 600)     # 1/nm
r = stack.rp(nu[:, None], q)         # complex array, shape (800, 600)

plot_dispersion(stack, nu, q)        # map of Im r_p
```

In-plane anisotropy and twist:

```python
from rpstack import moo3, plot_isofrequency

pair = Stack([Layer(moo3, 100), Layer(moo3, 100, twist=65)], substrate=sio2)
pair.rp(910, 0.02, phi=30)                   # q along 30 degrees from the lab x axis
pair.coefficients(910, 0.02, phi=30)         # r_pp, r_ps, r_sp, r_ss
plot_isofrequency(pair, nu=910, qmax=0.04)   # map over (qx, qy)
```

Graphene in a magnetic field, with Landau levels and the Hall conductivity:

```python
stack = Stack([graphene(EF=0, gamma=15, T=100, B=7), Layer(hbn, 30)], substrate=11.7)  # B in tesla
plot_dispersion(stack, nu, q)
```

![Im r_p of undoped graphene on hBN at 0 T and 7 T, and against field](assets/magnetic_field.png)

*Undoped graphene on hBN. Inter-Landau-level transitions couple to the hBN phonon polaritons. Drawn by
[`examples/magnetic_field.py`](examples/magnetic_field.py).*

## Units and conventions

| Quantity | Unit |
|---|---|
| wavenumber ν | cm⁻¹ |
| in-plane momentum q | nm⁻¹ (angular, 2π/λ) |
| thickness | nm |
| angles φ and twist | degrees, from the lab x axis |
| sheet conductivity | S |
| magnetic field | T, positive into the stack |

- Time dependence is exp(−iωt): absorbing materials have Im ε > 0 and Re σ > 0. Gain raises a warning, because it
  usually means the opposite convention.
- r_p is defined by the magnetic field, so it tends to +1 for a perfect conductor and Im r_p > 0 at polaritons.
- `nu`, `q` and `phi` broadcast like NumPy arrays.

## Materials

| Name | What | Source |
|---|---|---|
| `graphene(EF, gamma, T, local, B)` | intraband + interband conductivity; `local=False` keeps the q dependence (RPA); `B` adds Landau levels | Kubo; Barlas et al. 2007; Gusynin et al. 2007 |
| `drude_sheet(n, m, gamma)` | 2D electron gas; `m=(mx, my)` for black phosphorus and similar | Drude |
| `monolayer(eps, t)` | any 2D material with a known permittivity and thickness | |
| `hbn` | uniaxial, natural abundance | Caldwell et al., [Nat. Commun. 2014](https://arxiv.org/abs/1404.0494), Table S1 |
| `moo3` | biaxial α-MoO₃; x = [100], y = [001] | Álvarez-Pérez et al., [Adv. Mater. 2020](https://arxiv.org/abs/1912.06267), Table 1 |
| `sio2` | fused silica, 300–1400 cm⁻¹ | Lorentz fit to Franta et al., Proc. SPIE 2016 |
| `si` | constant 11.7 | |

A permittivity can be a number or any function of ν. Return one value for an isotropic medium, `(in-plane,
out-of-plane)` for a uniaxial one, or `(x, y, z)` for a biaxial one. Helpers build common forms:

```python
from rpstack import Sheet, drude, phonon, tabulated

sic = phonon(6.56, (797, 970, 5))                               # eps_inf, (TO, LO, damping)
gold = drude(nu_p=7.0e4, gamma=200)
mine = lambda nu: (phonon(4.9, (1360, 1614, 7))(nu), 3.0)       # uniaxial
data = tabulated([800, 900, 1000], [2 + 0.1j, 3 + 0.2j, 5 + 1j])  # measured values
flake = Sheet(lambda nu, q: (2e-4j, 5e-5j), twist=20)           # any 2D material: (sigma_xx, sigma_yy)
hall = Sheet((2e-5, 2e-5, 7.7e-5))                              # with a Hall part: (xx, yy, xy), yx = -xy
```

The numbers for `sic` and `gold` are placeholders to show the call, not reference data.

## Method

Each layer is solved with full retardation and p–s coupling. The surface admittance, a 2×2 matrix, is carried from
the substrate up. Only decaying exponentials appear, so large q and thick films do not overflow. A 2D material adds
its conductivity to the admittance. The derivation is at the top of [`core.py`](src/rpstack/core.py).

## Verification

To run the tests, clone the repository, then `pip install -e ".[test]"` and `pytest`.

| Reference | Covers | Largest difference |
|---|---|---|
| [NearFieldOptics](https://github.com/asmcleod/NearFieldOptics), `LayeredMediaTM` | hBN, polar films and graphene, six stacks, q up to 0.3 nm⁻¹ | 1×10⁻¹¹ (peak \|r_p\| up to 27) |
| Berreman 4×4 matrix exponential | twisted α-MoO₃, hBN and anisotropic sheets with a Hall part, all four coefficients | 1×10⁻⁷ relative (test tolerance) |
| [PyMoosh](https://github.com/AnMoreau/PyMoosh) | transparent twisted biaxial films in vacuum | 1×10⁻¹⁰ (test tolerance) |
| Quasi-static hBN mode formula (Dai et al. 2014) | film modes in both bands | 0.5 % (test tolerance) |
| Lindhard integral, done numerically | nonlocal graphene | 0.2 % (test tolerance) |
| Dirac Hamiltonian in a field, diagonalized numerically | graphene at 12 T, σ_xx and σ_xy | 1×10⁻⁴ relative (test tolerance) |
| Quantum Hall plateaus, 2e²/h × (1, 3, 5) | static σ_xy | 1×10⁻⁵ relative (test tolerance) |

The NearFieldOptics comparison is [`verification/compare_nearfieldoptics.py`](verification/compare_nearfieldoptics.py).

## Limits

- One principal axis of every layer must be normal to the surface. Tilted optic axes are not covered.
- Graphene in a magnetic field is local (no q dependence, so no Bernstein modes), and every Landau level has the same
  width. `EF` is the chemical potential, which at fixed carrier density would shift with field. The number of levels
  grows as 1/B; below about 0.01 T use `B=0`.
- Local graphene is wrong once q approaches ω/v_F (about 0.19 nm⁻¹ at 1000 cm⁻¹). Use `local=False` there; it is about
  15 times slower.
- `sio2` overstates the small loss between the phonon bands.
