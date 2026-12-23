"""Bilayer graphene: a bias between the layers opens a gap, and the plasmon differs from that of a single layer."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Stack, bilayer_graphene, graphene, plot_dispersion, sio2

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

fig, (left, middle, right) = plt.subplots(1, 3, figsize=(13, 3.8))
nu = np.linspace(100, 6000, 900)
for bias, color in ((0.0, "#8b8aa0"), (0.1, "#fbb040"), (0.25, "#f0603f")):
    sigma = bilayer_graphene(EF=0.0, bias=bias, gamma=40, T=77).sigma(nu, 0.0)
    left.plot(nu, sigma.real / 6.085e-5, color=color, lw=2, label=f"{bias} eV")
left.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Re σ (e²/4ħ)", ylim=(0, 9), title="undoped bilayer, bias between layers")
left.legend(frameon=False)

nu, q = np.linspace(200, 1700, 700), np.linspace(1e-3, 0.1, 500)
for ax, sheet, name in ((middle, graphene(0.2), "single layer"), (right, bilayer_graphene(0.2), "bilayer")):
    plot_dispersion(Stack([sheet], substrate=sio2), nu, q, ax=ax, vmax=2)
    ax.set_title(f"{name} on SiO$_2$, E$_F$ = 0.2 eV")
fig.savefig(here.with_suffix(".png"))
