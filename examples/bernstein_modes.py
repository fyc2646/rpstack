"""Graphene in a magnetic field: Bernstein modes appear once the conductivity depends on momentum."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Stack, graphene, plot_dispersion

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

nu, q = np.linspace(200, 900, 700), np.linspace(1e-3, 0.2, 500)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, local in zip(axes, (True, False)):
    sheet = graphene(EF=0.15, gamma=8, T=50, B=5, local=local)
    plot_dispersion(Stack([sheet], substrate=3.9), nu, q, ax=ax, vmax=1)
    ax.set_title(f"graphene at 5 T, {'local' if local else 'nonlocal'}")
fig.savefig(here.with_suffix(".png"))
