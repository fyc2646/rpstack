# Examples

Each script draws the figure below it. Run them from a clone, for example
`python examples/graphene_hbn.py`.

## Graphene on hBN

Doped graphene couples its plasmon to the hyperbolic phonon polaritons of hBN. The feature near 1150 cm⁻¹ comes from the
SiO₂ substrate. Code: [`graphene_hbn.py`](graphene_hbn.py)

![Im r_p of hBN on SiO2, without and with graphene](graphene_hbn.png)

## Twisted α-MoO₃

Contours of constant frequency for two films at 910 cm⁻¹. They are open at 0°, nearly flat at 65° and closed at 90°.
Code: [`twisted_moo3.py`](twisted_moo3.py)

![Isofrequency contours of two MoO3 films at three twist angles](twisted_moo3.png)

## Magnetic field

Undoped graphene has no plasmon, but its Landau-level transitions rise with field and anticross with the phonon polaritons of
hBN. Code: [`magnetic_field.py`](magnetic_field.py)

![Im r_p of graphene on hBN at 7 T, and against field](magnetic_field.png)

## Acoustic plasmon

A metal 1 nm away screens the plasmon and slows it down. The local model lets it fall below the Fermi velocity, which is
wrong. The nonlocal model keeps it above. Code: [`acoustic_plasmon.py`](acoustic_plasmon.py)

![Acoustic plasmon of graphene near a metal, local and nonlocal](acoustic_plasmon.png)

## Bernstein modes

In a magnetic field, the local model gives a plain magnetoplasmon. With the momentum dependence of the Landau-level
transitions, Bernstein modes branch off it and run backwards. Code: [`bernstein_modes.py`](bernstein_modes.py)

![Graphene at 5 T with a local and a nonlocal conductivity](bernstein_modes.png)

## Bilayer graphene

Left: a bias between the layers opens a gap in the absorption. Right: the plasmon of a single layer and of a bilayer at the
same Fermi energy. Code: [`bilayer_graphene.py`](bilayer_graphene.py)

![Conductivity of biased bilayer graphene, and plasmons of a single layer and a bilayer](bilayer_graphene.png)

## Mode finder

`find_modes` follows every branch of the map as a line. The dip in propagation length near 1120 cm⁻¹ is where the branch
crosses a phonon of SiO₂. Code: [`mode_finder.py`](mode_finder.py)

![Dispersion of graphene on hBN with its modes, and the wavelength and propagation length of the longest branch](mode_finder.png)

## Launched waves

The field a dipole launches from 50 nm above the surface: circular plasmons, hyperbolic wavefronts, and a beam that hardly
spreads. Code: [`launched_waves.py`](launched_waves.py)

![Real-space waves on graphene, a MoO3 film and a twisted pair](launched_waves.png)

## Near-field spectra

Graphene strengthens the SiO₂ phonon peak in a near-field spectrum and moves it up in frequency. The tip model comes from
[spheroid-snom](https://github.com/fyc2646/spheroid-snom), which takes the stack as its sample. Code:
[`snom_spectrum.py`](snom_spectrum.py)

![Near-field spectra of SiO2 with and without graphene](snom_spectrum.png)
