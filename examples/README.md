# Examples

Each script is self-contained and draws the figure below it. Run them from a clone, for example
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
