"""Reflection coefficient r_p(omega, q) of stacks of anisotropic layers and 2D materials.

Units: wavenumbers nu in cm^-1, in-plane momenta q in 1/nm, thicknesses in nm, angles in
degrees, sheet conductivities in siemens. Time dependence exp(-i omega t), so absorbing
materials have Im(eps) > 0 and Re(sigma) > 0.
"""

from .core import Layer, Sheet, Stack
from .materials import (drude, drude_sheet, graphene, hbn, monolayer, moo3, phonon, si, sio2,
                        tabulated)
from .plotting import plot_dispersion, plot_isofrequency

__all__ = ["Layer", "Sheet", "Stack", "drude", "drude_sheet", "graphene", "hbn", "monolayer",
           "moo3", "phonon", "plot_dispersion", "plot_isofrequency", "si", "sio2", "tabulated"]
