"""Graphene close to a metal: screening slows the plasmon down to the Fermi velocity. The local model lets it go
slower still, which is wrong; the nonlocal one keeps it above v_F."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Layer, Stack, drude, graphene, plot_dispersion
from rpstack.materials import EV, HBAR_VF

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

metal = drude(nu_p=7e4, gamma=200)  # a gold-like metal
nu, q = np.linspace(100, 900, 500), np.linspace(1e-3, 0.25, 500)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, local in zip(axes, (True, False)):
    stack = Stack([graphene(EF=0.1, gamma=10, T=50, local=local), Layer(3.0, 1)], substrate=metal)
    plot_dispersion(stack, nu, q, ax=ax, vmax=1)
    ax.plot(q * 1e3, q * HBAR_VF * EV, "--", color="white", lw=1)
    ax.set(ylim=(nu[0], nu[-1]), title=f"{'local' if local else 'nonlocal'} graphene, 1 nm above a metal")
    ax.text(0.97, 0.05, "dashed: ω = v$_F$q", color="white", ha="right", transform=ax.transAxes)
fig.savefig(here.with_suffix(".png"))
