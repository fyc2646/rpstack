"""Draws the README figure: python examples/gallery.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Layer, Stack, graphene, hbn, moo3, plot_dispersion, plot_isofrequency, sio2

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 12,
                     "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")

nu, q = np.linspace(700, 1700, 800), np.linspace(1e-3, 0.12, 600)
stack = Stack([graphene(EF=0.4), Layer(hbn, 30)], substrate=sio2)
plot_dispersion(stack, nu, q, ax=ax[0], vmax=3)
ax[0].set_title("Graphene / hBN (30 nm) / SiO$_2$")
ax[0].set_box_aspect(1)

film = Stack([Layer(moo3, 150)], substrate=sio2)
plot_isofrequency(film, nu=910, qmax=0.04, n=601, ax=ax[1])
ax[1].set_title("α-MoO$_3$ (150 nm) / SiO$_2$, 910 cm$^{-1}$")

twisted = Stack([Layer(moo3, 100), Layer(moo3, 100, twist=65)], substrate=sio2)
plot_isofrequency(twisted, nu=910, qmax=0.04, n=601, ax=ax[2])
ax[2].set_title("Two α-MoO$_3$ films (100 nm), 65° twist")

out = Path(__file__).parents[1] / "assets" / "gallery.png"
fig.savefig(out, dpi=160)
print(out)
