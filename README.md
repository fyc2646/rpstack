<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="rpstack" width="360">
  </picture>
</p>

<p align="center"><strong>Polariton dispersion of van der Waals stacks, from the reflection coefficient r<sub>p</sub>(ω, q)</strong></p>

<p align="center">
  <a href="https://github.com/fyc2646/rpstack/actions/workflows/tests.yml"><img src="https://github.com/fyc2646/rpstack/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://github.com/fyc2646/rpstack/releases"><img src="https://img.shields.io/github/v/release/fyc2646/rpstack?label=release&color=f0603f" alt="release"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-97ca00" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/materials.md">Materials</a> ·
  <a href="docs/theory.md">Theory</a> ·
  <a href="docs/verification.md">Verification</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png">
    <img src="assets/hero-light.png" alt="Maps of Im r_p: graphene on hBN, a MoO3 film, two twisted MoO3 films, and graphene on hBN against magnetic field" width="100%">
  </picture>
</p>

`rpstack` computes the reflection coefficient of stacks of anisotropic films and 2D materials at any frequency and
in-plane momentum. Peaks of Im r<sub>p</sub> are the polaritons of the stack: plasmons in graphene, hyperbolic phonon
polaritons in hBN and α-MoO₃, and their hybrids.

- **Anisotropic films.** Isotropic, uniaxial and biaxial layers, each with its own twist angle, with p–s coupling.
- **2D materials.** Graphene (local, nonlocal, and with Landau levels), bilayer graphene, anisotropic electron gases,
  excitons, or your own conductivity.
- **Mode finder.** Wavelength, propagation length, quality factor and group velocity of every polariton branch.
- **Real-space waves.** The field a tip-like dipole launches, from circular plasmons to canalized beams.
- **Exact and stable.** Full retardation, and no overflow at large momentum or in thick films.
- **Fast.** A 900 × 700 dispersion map takes about 0.2 s on a laptop. NumPy is the only dependency.
- **Checked.** Agrees with an independent code to 10⁻¹¹, and with [other references](docs/verification.md).

## Install

```bash
pip install "rpstack[plot] @ git+https://github.com/fyc2646/rpstack"
```

Leave out `[plot]` if you don't need the plot functions, which use Matplotlib.

## Quick start

List the layers from top to bottom, then ask for r<sub>p</sub> on any grid:

```python
import numpy as np
from rpstack import Layer, Stack, graphene, hbn, sio2, plot_dispersion

stack = Stack([graphene(EF=0.4), Layer(hbn, 30)], substrate=sio2)

nu = np.linspace(700, 1700, 800)     # wavenumber, cm^-1
q = np.linspace(1e-3, 0.12, 500)     # in-plane momentum, 1/nm
r = stack.rp(nu[:, None], q)         # complex array, shape (800, 500)

plot_dispersion(stack, nu, q)        # map of Im r_p
```

Twisted films, with a map over the direction of the momentum:

```python
from rpstack import moo3, plot_isofrequency

pair = Stack([Layer(moo3, 100), Layer(moo3, 100, twist=65)], substrate=sio2)
plot_isofrequency(pair, nu=910, qmax=0.04)
```

The branches themselves, from the poles of r<sub>p</sub> at complex momentum:

```python
from rpstack import find_modes

for mode in find_modes(stack, nu, q=(2e-3, 0.12)):
    mode.nu, mode.wavelength, mode.propagation_length, mode.group_velocity    # cm^-1, nm, nm, units of c
```

The waves launched by a dipole 50 nm above the twisted pair, on an 8 µm square:

```python
from rpstack import plot_field

plot_field(pair, nu=910, size=8000, height=50)
```

A new material is a number or a function of wavenumber, with a tuple for an anisotropic one:

```python
from rpstack import phonon

my_crystal = (phonon(4.9, (1360, 1614, 7)), 3.0)    # (in-plane, out-of-plane)
stack = Stack([Layer(my_crystal, 50)], substrate=11.7)
```

## Examples

Short scripts, with their figures, are in the [gallery](examples/README.md):

- **Graphene on hBN:** plasmons hybridize with hyperbolic phonon polaritons.
- **Twisted α-MoO₃:** open contours flatten, then close, as one film is rotated.
- **Magnetic field:** Landau-level transitions couple to the phonon polaritons of hBN.
- **Acoustic plasmon:** why graphene near a metal needs the nonlocal model.
- **Bernstein modes:** what momentum adds to graphene in a magnetic field.
- **Bilayer graphene:** a bias opens a gap, and the plasmon changes.
- **Mode finder:** the branches of graphene on hBN, with their wavelength and propagation length.
- **Launched waves:** circular, hyperbolic and canalized wavefronts.
- **Near-field spectra:** graphene on SiO₂ seen by a realistic tip, with
  [spheroid-snom](https://github.com/fyc2646/spheroid-snom).

## Documentation

- [Materials](docs/materials.md): the built-in materials and their sources, how to define your own, units and signs.
- [Theory](docs/theory.md): how r<sub>p</sub> is calculated, and what the model leaves out.
- [Verification](docs/verification.md): every reference the code is checked against, and how to repeat it.

## Related projects

- [NearFieldOptics](https://github.com/asmcleod/NearFieldOptics) and [snompy](https://pypi.org/project/snompy/): near-field
  microscopy signals, with reflection coefficients of layered samples.
- [spheroid-snom](https://github.com/fyc2646/spheroid-snom): near-field spectra with a spheroidal tip. It accepts an
  `rpstack` stack as its sample.
- [pyGTM](https://github.com/pyMatJ/pyGTM): 4×4 transfer matrices for arbitrary permittivity tensors, including tilted axes.
- [PyMoosh](https://github.com/AnMoreau/PyMoosh): multilayer optics, guided modes and optimization.

## Contributing

Bug reports, questions and new materials are welcome in the [issues](https://github.com/fyc2646/rpstack/issues). For a pull
request, run the tests first:

```bash
git clone https://github.com/fyc2646/rpstack && cd rpstack
pip install -e ".[test]"
pytest
```

A new material preset needs a published source for its parameters.

## Citing

If `rpstack` helps your work, please cite it with the "Cite this repository" button on GitHub, along with the papers
behind the [material parameters](docs/materials.md#built-in-materials) you use.

## License

[MIT](LICENSE)
