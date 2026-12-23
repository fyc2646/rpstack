"""Graphene plasmons hybridize with the hyperbolic phonon polaritons of hBN."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Layer, Stack, graphene, hbn, plot_dispersion, sio2

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

stacks = {
    "hBN (30 nm) / SiO$_2$": Stack([Layer(hbn, 30)], substrate=sio2),
    "graphene / hBN (30 nm) / SiO$_2$": Stack([graphene(EF=0.4), Layer(hbn, 30)], substrate=sio2),
}
nu = np.linspace(700, 1700, 800)  # cm^-1
q = np.linspace(1e-3, 0.12, 500)  # 1/nm

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (title, stack) in zip(axes, stacks.items()):
    plot_dispersion(stack, nu, q, ax=ax, vmax=3)
    ax.set_title(title)
fig.savefig(here.with_suffix(".png"))
