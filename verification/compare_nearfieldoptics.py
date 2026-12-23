"""Compare rpstack with NearFieldOptics (A. S. McLeod, MIT license), an independent r_p code.

NearFieldOptics is not on PyPI. Put its repository and the author's helper package in one folder,

    git clone https://github.com/asmcleod/NearFieldOptics DIR/NearFieldOptics
    git clone https://github.com/asmcleod/common DIR/common
    pip install scipy sympy matplotlib
    python verification/compare_nearfieldoptics.py DIR

Its q is in rad/cm, its thicknesses in cm and its conductivities in cm/s (Gaussian units).
It covers uniaxial layers and isotropic sheets; it has no in-plane anisotropy.

This uses its transfer-matrix solver, LayeredMediaTM. Its default solver, LayeredMedia, applies a
recursion that assumes r' = -r at every interface. A conductive sheet breaks that, so LayeredMedia gives wrong
results when a sheet lies above a finite layer (checked against a direct solve of the interface conditions).
"""
import contextlib
import io
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
with contextlib.redirect_stdout(io.StringIO()):
    from NearFieldOptics import Materials as Mat
    from NearFieldOptics.Materials.material_types import AnisotropicMaterial, IsotropicMaterial, IsotropicSurface

from rpstack import Layer, Sheet, Stack, graphene, hbn, phonon
from rpstack.core import Z0

nu = np.linspace(700, 1700, 201)
q = np.geomspace(1e-5, 0.3, 160)  # 1/nm, inside the light cone to 30-70x the free-space momentum


class SameSheet(IsotropicSurface):
    """A NearFieldOptics surface that uses an rpstack conductivity."""

    def __init__(self, sheet):
        super().__init__()
        self.sheet = sheet

    def conductivity(self, freq, q=0, **kwargs):
        return self.sheet.sigma(np.asarray(freq), 0.0) * Z0 * 3e10 / (4 * np.pi)


def nfo_phonon(eps_inf, *modes):
    return [(eps_inf * (lo**2 - to**2), to, g) for to, lo, g in modes]


BN = AnisotropicMaterial(eps_infinity=[4.90, 4.90, 2.95],
                         eps_lps=[nfo_phonon(4.90, (1360, 1614, 7))] * 2 + [nfo_phonon(2.95, (760, 825, 2))])
POLAR = IsotropicMaterial(eps_infinity=2.4, eps_lps=nfo_phonon(2.4, (1050, 1200, 15)))
polar = phonon(2.4, (1050, 1200, 15))
SI = IsotropicMaterial(eps_infinity=11.7)
g1, g2 = graphene(EF=0.4), graphene(EF=0.15, gamma=60)

cases = {
    "bulk polar crystal": (Stack([], polar), POLAR),
    "hBN 30 nm / Si": (Stack([Layer(hbn, 30)], 11.7), Mat.LayeredMediaTM((BN, 30e-7), exit=SI)),
    "hBN / polar film / Si": (Stack([Layer(hbn, 25), Layer(polar, 285)], 11.7),
                              Mat.LayeredMediaTM((BN, 25e-7), (POLAR, 285e-7), exit=SI)),
    "graphene / hBN / polar": (Stack([g1, Layer(hbn, 30)], polar),
                               Mat.LayeredMediaTM(SameSheet(g1), (BN, 30e-7), exit=POLAR)),
    "hBN / graphene / hBN / polar / Si": (Stack([Layer(hbn, 8.5), g1, Layer(hbn, 23), Layer(polar, 285)], 11.7),
                                          Mat.LayeredMediaTM((BN, 8.5e-7), SameSheet(g1), (BN, 23e-7), (POLAR, 285e-7), exit=SI)),
    "graphene / hBN 3 nm / graphene / hBN / Si": (Stack([g1, Layer(hbn, 3), g2, Layer(hbn, 20)], 11.7),
                                                  Mat.LayeredMediaTM(SameSheet(g1), (BN, 3e-7), SameSheet(g2), (BN, 20e-7), exit=SI)),
}
own = Mat.SingleLayerGraphene(chemical_potential=0.4 * 8065.544, gamma=20)

print(f"{len(nu)} x {len(q)} points, {nu[0]:.0f}-{nu[-1]:.0f} cm^-1, q = {q[0]:g}-{q[-1]:g} 1/nm\n")
print(f"{'stack':44s} max |r_p|   max |difference|")
worst = 0
for name, (ours, theirs) in cases.items():
    with contextlib.redirect_stdout(io.StringIO()):
        b = np.asarray(theirs.reflection_p(nu, q=q * 1e7))
    a = ours.rp(nu[:, None], q)
    worst = max(worst, np.abs(a - b).max())
    print(f"{name:44s} {np.abs(a).max():9.3g}   {np.abs(a - b).max():.2e}")
a = graphene(EF=0.4, T=0).sigma(nu, 0.0)
b = np.asarray(own.conductivity(nu)) * 4 * np.pi / 3e10 / Z0
print(f"\ngraphene conductivity, both models at T = 0:   max relative difference {np.abs(a / b - 1).max():.2e}"
      "   (they use alpha = 1/137)")
assert worst < 1e-9
