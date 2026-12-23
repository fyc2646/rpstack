"""Reflection coefficient r_p(omega, q) of stacks of anisotropic layers and 2D materials.

Units: wavenumbers nu in cm^-1, in-plane momenta q in 1/nm, thicknesses in nm, angles in
degrees, sheet conductivities in siemens. Time dependence exp(-i omega t), so absorbing
materials have Im(eps) > 0 and Re(sigma) > 0.
"""

from .core import Layer, Sheet, Stack
from .fields import dipole_field
from .materials import (bilayer_graphene, black_phosphorus, drude, drude_sheet, exciton, gold, graphene, h10b15n, h10bn, h11b15n, h11bn, hbn,
                        monolayer, moo3, phonon, si, sic, sio2, tabulated, v2o5)
from .modes import Mode, find_modes
from .plotting import plot_dispersion, plot_field, plot_isofrequency

__all__ = ["Layer", "Mode", "Sheet", "Stack", "bilayer_graphene", "black_phosphorus", "dipole_field", "drude", "drude_sheet", "exciton",
           "find_modes", "gold", "graphene", "h10b15n", "h10bn", "h11b15n", "h11bn", "hbn", "monolayer", "moo3", "phonon",
           "plot_dispersion", "plot_field", "plot_isofrequency", "si", "sic", "sio2", "tabulated", "v2o5"]
