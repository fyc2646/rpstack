"""Twisting two alpha-MoO3 films turns open, hyperbolic isofrequency contours into flat and closed ones."""

from pathlib import Path

import matplotlib.pyplot as plt

from rpstack import Layer, Stack, moo3, plot_isofrequency, sio2

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, twist in zip(axes, (0, 65, 90)):
    pair = Stack([Layer(moo3, 100), Layer(moo3, 100, twist=twist)], substrate=sio2)
    plot_isofrequency(pair, nu=910, qmax=0.04, n=501, ax=ax, vmax=2.5)
    ax.set_title(f"two 100 nm α-MoO$_3$ films, {twist}° twist")
fig.savefig(here.with_suffix(".png"))
