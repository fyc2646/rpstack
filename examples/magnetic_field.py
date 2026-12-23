"""Landau-level transitions of undoped graphene couple to the phonon polaritons of hBN."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Layer, Stack, graphene, hbn, plot_dispersion, si

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))


def stack(B):
    return Stack([graphene(EF=0, gamma=15, T=100, B=B), Layer(hbn, 30)], substrate=si)


nu, q = np.linspace(600, 1800, 800), np.linspace(1e-3, 0.1, 500)
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
plot_dispersion(stack(7), nu, q, ax=left, vmax=2)
left.set_title("graphene / hBN (30 nm) / Si at 7 T")

fields = np.linspace(0.5, 15, 400)
fan = np.array([stack(B).rp(nu, 0.03).imag for B in fields]).T
mesh = right.pcolormesh(fields, nu, fan, cmap="magma", vmin=0, vmax=2, shading="nearest", rasterized=True)
fig.colorbar(mesh, ax=right, label="Im $r_p$")
right.set(xlabel="Magnetic field (T)", ylabel="Wavenumber (cm$^{-1}$)", title="same stack at q = 30 µm$^{-1}$")
fig.savefig(here.with_suffix(".png"))
