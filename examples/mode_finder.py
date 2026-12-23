"""The polariton branches of graphene on hBN: their dispersion, wavelength and propagation length."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rpstack import Layer, Stack, find_modes, graphene, hbn, plot_dispersion, sio2

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

stack = Stack([graphene(EF=0.4), Layer(hbn, 30)], substrate=sio2)
nu = np.linspace(700, 1700, 201)
modes = [m for m in find_modes(stack, nu, q=(2e-3, 0.12)) if len(m.nu) > 5]

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
plot_dispersion(stack, np.linspace(700, 1700, 800), np.linspace(1e-3, 0.12, 500), ax=left, vmax=3)
for mode in modes:
    left.plot(mode.q.real * 1e3, mode.nu, color="cyan", lw=1)
left.set_title("Im r$_p$ and the modes found")

plasmon = max(modes, key=lambda m: len(m.nu))
right.semilogy(plasmon.nu, plasmon.wavelength, color="#f0603f", lw=2, label="wavelength")
right.semilogy(plasmon.nu, plasmon.propagation_length, color="#8a6fd1", lw=2, label="propagation length")
right.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Length (nm)", title="the longest branch")
right.legend(frameon=False)
fig.savefig(here.with_suffix(".png"))
