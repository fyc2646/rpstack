# Materials

A material is a number or a function of wavenumber. There is nothing to register: pass it to `Layer`, `Sheet` or
`substrate`.

- [Built-in materials](#built-in-materials)
- [Define a bulk material](#define-a-bulk-material)
- [Define a 2D material](#define-a-2d-material)
- [Units and signs](#units-and-signs)

## Built-in materials

| Bulk | What | Source |
|---|---|---|
| `hbn` | uniaxial, natural isotope abundance | Caldwell et al., *Nat. Commun.* **5**, 5221 (2014), Table S1 ([arXiv](https://arxiv.org/abs/1404.0494)) |
| `h10bn`, `h11bn`, `h10b15n`, `h11b15n` | hBN with isotopically pure boron, and with ¹⁵N | [arXiv:2611.13319](https://arxiv.org/abs/2611.13319), Table 1 |
| `v2o5` | biaxial α-V₂O₅, x = [100], y = [001] | Taboada-Gutiérrez et al., *Nat. Mater.* **19**, 964 (2020), Methods ([arXiv](https://arxiv.org/abs/2501.08705)) |
| `sic` | silicon carbide, isotropic, 450–5000 cm⁻¹ | Joulain et al., *Surf. Sci. Rep.* **57**, 59 (2005), Eq. 22 ([arXiv](https://arxiv.org/abs/physics/0504068)) |
| `gold` | Drude metal for the infrared | Olmon et al., *Phys. Rev. B* **86**, 235147 (2012): 8.45 eV, 14 fs |
| `moo3` | biaxial α-MoO₃, x = [100], y = [001] | Álvarez-Pérez et al., *Adv. Mater.* **32**, 1908176 (2020), Table 1 ([arXiv](https://arxiv.org/abs/1912.06267)) |
| `sio2` | fused silica, 300–1400 cm⁻¹ | Lorentz fit to Franta et al., *Proc. SPIE* **9890**, 989014 (2016) |
| `si` | constant 11.7 | |

The `sio2` fit overstates the small loss between the phonon bands. Phonon frequencies differ by about 2 cm⁻¹ between
studies. Close to a band edge that changes a polariton wavelength by 10 % or more; the V₂O₅ wavelengths measured in its
source paper, for example, are met within 3 cm⁻¹.

| 2D | What |
|---|---|
| `graphene(EF, gamma, T)` | local conductivity, intraband and interband |
| `graphene(..., local=False)` | keeps the q dependence: random-phase approximation with number-conserving damping |
| `graphene(..., B=7)` | Landau levels in a magnetic field (T), with the Hall conductivity |
| `graphene(..., B=7, local=False)` | the same at finite q, which adds Bernstein modes |
| `bilayer_graphene(EF, bias, gamma, T)` | Bernal bilayer as one sheet, local; `bias` between the layers (eV) opens a gap. Hopping 0.381 eV from Kuzmenko et al., *PRB* **80**, 165406 (2009) |
| `drude_sheet(n, m, gamma, B)` | 2D electron gas; `m=(mx, my)` for an anisotropic one, `B` for cyclotron motion |
| `black_phosphorus(n, gamma, B)` | doped monolayer, x along the armchair direction; masses from Low et al., *PRL* **113**, 106802 (2014) |
| `exciton(E0, radiative, nonradiative, dephasing, background, t)` | exciton of a monolayer semiconductor; Eq. 1 of Epstein et al., *2D Mater.* **7**, 035031 (2020) |
| `monolayer(eps, t)` | any 2D material with a known permittivity and thickness |

There are no presets for MoS₂, MoSe₂, WS₂ and WSe₂, because the resonance energy and widths depend on the sample. As an
example, that paper reports for WS₂ in hBN at 4 K a background of 12 and rates of 2.43 (radiative), 1.99 (nonradiative) and
0.04 meV (dephasing), with the exciton near 2.09 eV: `exciton(2.09, 2.43, 1.99, 0.04, background=12)`.

`EF` is in eV, `gamma` in cm⁻¹ (5309 / τ in fs), `T` in K, `n` in cm⁻² and `m` in electron masses.

## Define a bulk material

```python
from rpstack import Layer, Stack, drude, phonon, tabulated

glass = 2.1                                  # constant
sic = phonon(6.56, (797, 970, 5))            # eps_inf, then (TO, LO, damping) for each phonon
metal = drude(nu_p=7e4, gamma=200)           # plasma wavenumber, damping
film = tabulated([800, 900, 1000], [2 + 0.1j, 3 + 0.2j, 5 + 1j])   # measured permittivity


def my_eps(nu):                              # any formula
    return 3.0 + 1e5 / (900**2 - nu**2 - 10j * nu)


stack = Stack([Layer(my_eps, 20)], substrate=sic)
```

The parameter values on this page only illustrate the calls. They are not reference data.

For an anisotropic material, use a tuple. Its entries can be any of the forms above:

```python
uniaxial = (phonon(4.9, (1360, 1614, 7)), phonon(2.95, (760, 825, 2)))     # (in-plane, out-of-plane)
biaxial = (phonon(5.0, (820, 970, 5)), phonon(5.5, (545, 850, 5)), 4.0)    # (x, y, z)

Layer(biaxial, 100, twist=30)                # thickness in nm, twist in degrees
```

`tabulated` interpolates linearly and raises an error outside its table.

## Define a 2D material

Start from whichever quantity you know:

```python
from rpstack import Sheet, drude_sheet, monolayer

# permittivity and thickness (nm)
tmd = monolayer(lambda nu: 15 + 2e7 / (15000**2 - nu**2 - 300j * nu), t=0.65)

# carrier density and effective masses
gas = drude_sheet(n=1e13, m=(0.15, 0.7), gamma=30)


# sheet conductivity in siemens
def my_sigma(nu, q):
    return 2e-4j * 1000 / (nu + 20j), 5e-5j * 1000 / (nu + 20j)    # (xx, yy)


sheet = Sheet(my_sigma, twist=20)
```

A conductivity can be one value for an isotropic sheet, `(xx, yy)`, or `(xx, yy, xy)` with a Hall part, where
σ_yx = −σ_xy. It receives q as well, so nonlocal models work.

If `monolayer` is anisotropic, give it a function that returns a tuple, not a tuple of functions.

## Units and signs

| Quantity | Unit |
|---|---|
| wavenumber | cm⁻¹ |
| in-plane momentum q | nm⁻¹ (angular, 2π/λ) |
| thickness | nm |
| angles `phi` and `twist` | degrees, from the lab x axis |
| sheet conductivity | S |
| magnetic field | T, positive into the stack |

- Time dependence is exp(−iωt), so absorbing materials have Im ε > 0 and Re σ > 0. If your data uses the other convention,
  take its complex conjugate. Gain raises a warning, because it usually means the wrong sign.
- r_p is defined by the magnetic field: it tends to +1 for a perfect conductor, and Im r_p > 0 at polaritons.
- `nu`, `q` and `phi` broadcast like NumPy arrays, so material functions receive arrays. Use `np.sqrt`, not `math.sqrt`.
