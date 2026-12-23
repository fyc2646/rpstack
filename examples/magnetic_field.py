"""Undoped graphene on hBN in a magnetic field: python examples/magnetic_field.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Layer, Stack, graphene, hbn, plot_dispersion, si

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 12,
                     "axes.titlelocation": "left"})


def stack(B):
    return Stack([graphene(EF=0.0, gamma=15, T=100, B=B), Layer(hbn, 30)], substrate=si)


nu, q = np.linspace(600, 1800, 800), np.linspace(1e-3, 0.1, 500)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
for a, B in zip(ax, (0, 7)):
    plot_dispersion(stack(B), nu, q, ax=a, vmax=2)
    a.set_title(f"Graphene / hBN (30 nm) / Si, {B} T")

fields, q0 = np.linspace(0.5, 15, 400), 0.03
fan = np.array([stack(B).rp(nu, q0).imag for B in fields]).T
mesh = ax[2].pcolormesh(fields, nu, fan, cmap="magma", vmin=0, vmax=2, shading="nearest", rasterized=True)
fig.colorbar(mesh, ax=ax[2], label="Im $r_p$")
ax[2].set(xlabel="Magnetic field (T)", title=f"Same stack at q = {q0 * 1e3:.0f} µm$^{{-1}}$")

out = Path(__file__).parents[1] / "assets" / "magnetic_field.png"
fig.savefig(out, dpi=160)
print(out)
