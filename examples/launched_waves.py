"""Waves launched by a dipole, the way the tip of a near-field microscope does."""

from pathlib import Path

import matplotlib.pyplot as plt

from rpstack import Layer, Stack, graphene, hbn, moo3, plot_field, sio2

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

cases = [
    ("graphene / hBN, 1000 cm$^{-1}$", Stack([graphene(EF=0.4), Layer(hbn, 30)], sio2), 1000, 2000),
    ("α-MoO$_3$ (150 nm), 910 cm$^{-1}$", Stack([Layer(moo3, 150)], sio2), 910, 8000),
    ("two films, 65° twist, 910 cm$^{-1}$", Stack([Layer(moo3, 100), Layer(moo3, 100, twist=65)], sio2), 910, 8000),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (title, stack, nu, size) in zip(axes, cases):
    plot_field(stack, nu, size, height=50, ax=ax)
    ax.set_title(title)
fig.savefig(here.with_suffix(".png"))
