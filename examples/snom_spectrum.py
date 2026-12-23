"""Near-field spectra of graphene on SiO2 with a realistic tip.

Needs spheroid-snom 0.4: pip install git+https://github.com/fyc2646/spheroid-snom
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from spheroid_snom import Sample, Tip, nearfield_spectrum

from rpstack import Stack, graphene, sio2

here = Path(__file__)
plt.style.use(here.with_name("readable.mplstyle"))

tip = Tip(radius=25, length=600, amplitude=50, h0=2)  # nm
nu = np.linspace(850, 1250, 201)
samples = {"SiO$_2$": Stack([], sio2)}
samples |= {f"graphene, E$_F$ = {EF} eV": Stack([graphene(EF, gamma=40)], sio2) for EF in (0.2, 0.4)}

fig, ax = plt.subplots(figsize=(5.4, 3.8))
for (label, stack), color in zip(samples.items(), ("#8b8aa0", "#fbb040", "#f0603f")):
    spectrum = nearfield_spectrum(tip, stack, nu, harmonics=(3,), reference=Sample(11.7))[0]
    ax.plot(nu, np.abs(spectrum), color=color, lw=2, label=label)
ax.set(xlabel="Wavenumber (cm$^{-1}$)", ylabel="Near-field amplitude s$_3$ / s$_3$(Si)")
ax.legend(frameon=False)
fig.savefig(here.with_suffix(".png"))
