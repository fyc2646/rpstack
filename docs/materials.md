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
| `moo3` | biaxial α-MoO₃, x = [100], y = [001] | Álvarez-Pérez et al., *Adv. Mater.* **32**, 1908176 (2020), Table 1 ([arXiv](https://arxiv.org/abs/1912.06267)) |
| `sio2` | fused silica, 300–1400 cm⁻¹ | Lorentz fit to Franta et al., *Proc. SPIE* **9890**, 989014 (2016) |
| `si` | constant 11.7 | |

The `sio2` fit overstates the small loss between the phonon bands.

| 2D | What |
|---|---|
| `graphene(EF, gamma, T)` | local conductivity, intraband and interband |
| `graphene(..., local=False)` | keeps the q dependence: random-phase approximation with number-conserving damping |
| `graphene(..., B=7)` | Landau levels in a magnetic field (T), with the Hall conductivity |
| `drude_sheet(n, m, gamma)` | 2D electron gas; `m=(mx, my)` for black phosphorus and similar |
| `monolayer(eps, t)` | any 2D material with a known permittivity and thickness |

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
