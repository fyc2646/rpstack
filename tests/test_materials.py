"""Material presets, against the features and the measurements reported for them."""

import numpy as np
import pytest

from rpstack import (Layer, Stack, black_phosphorus, exciton, find_modes, gold, h10b15n, h10bn, h11b15n, h11bn, hbn, monolayer,
                     moo3, si, sic, sio2, v2o5)

BANDS = {  # material: TO and LO wavenumbers of each axis, as printed in the sources
    hbn: ((1360, 1614), (760, 825)), h10bn: ((1392, 1640), (785, 845)), h11bn: ((1356, 1610), (755, 814)),
    h10b15n: ((1374, 1624), (774, 829)), h11b15n: ((1339, 1582), (750, 809)),
    moo3: ((821.4, 963.0), (544.6, 850.1), (956.7, 1006.9)), v2o5: ((765, 952), (506, 842), (976, 1037))}


@pytest.mark.parametrize("material", BANDS, ids=lambda m: m.__name__)
def test_bands_and_passivity(material):
    """Absorption peaks at each TO wavenumber, and Re(eps) crosses zero at each LO wavenumber."""
    nu = np.linspace(400, 1800, 140_001)
    axes = material(nu)
    for eps, (to, lo) in zip(axes, BANDS[material], strict=True):
        assert np.all(eps.imag > 0)
        assert nu[np.argmax(eps.imag)] == pytest.approx(to, abs=1.0)
        window = (nu > lo - 30) & (nu < lo + 30)
        crossing = nu[window][np.argmin(np.abs(eps.real[window]))]
        assert crossing == pytest.approx(lo, abs=3.0)
        assert eps.real[np.searchsorted(nu, (to + lo) / 2)] < 0


def test_measured_polariton_wavelengths():
    """s-SNOM wavelengths on 300 nm SiO2 / Si. The papers give each phonon frequency to about 2 cm^-1, so the
    calculation should meet the measurement within a few cm^-1."""
    def wavelength(material, d, nu, phi):
        stack = Stack([Layer(material, d), Layer(sio2, 300)], si)
        return max(m.wavelength[0] for m in find_modes(stack, nu, (2e-3, 0.03), phi))

    for material, d, nu, phi, measured, reach in (
            (h10b15n, 51, 1446.0, 0, 1580, 8), (h11b15n, 57, 1406.0, 0, 1460, 8),  # arXiv:2611.13319, Fig. 2
            (v2o5, 105, 1026.0, 0, 915, 3), (v2o5, 105, 1026.0, 90, 800, 3)):  # arXiv:2501.08705, Fig. 2
        below, above = wavelength(material, d, nu - reach, phi), wavelength(material, d, nu + reach, phi)
        assert min(below, above) < measured < max(below, above)
    stack = Stack([Layer(v2o5, 105), Layer(sio2, 300)], si)
    mode = find_modes(stack, np.linspace(1020, 1030, 11), (3e-3, 0.03))[0]
    assert np.interp(1026, mode.nu, mode.group_velocity) == pytest.approx(-0.0009, rel=0.2)  # measured, same paper


def test_silicon_carbide_and_gold():
    nu = np.linspace(940, 960, 20001)
    assert nu[np.argmin(np.abs(sic(nu).real + 1))] == pytest.approx(948, abs=0.5)  # surface phonon polariton limit
    assert sic(1e-3).real == pytest.approx(6.7 * (969 / 793) ** 2)
    nu = np.array([500.0, 1000.0, 3000.0])
    reflectance = np.abs(Stack([], gold).coefficients(nu, 0.0)[3]) ** 2
    assert np.all((reflectance > 0.97) & (reflectance < 1))
    # hbar omega_p = 8.45 eV and tau = 14 fs, from the zero-frequency conductivity eps0 omega_p^2 tau
    sigma0 = 8.8541878e-12 * (8.45 * 1.602176634e-19 / 1.054571817e-34) ** 2 * 14e-15
    w = 2 * np.pi * 2.99792458e10 * 1e-2
    assert (-1j * w * 8.8541878e-12 * (gold(1e-2) - 1)).real == pytest.approx(sigma0, rel=1e-3)


def test_black_phosphorus_plasmons_follow_the_masses():
    for holes, my in ((False, 0.7), (True, 1.0)):
        stack = Stack([black_phosphorus(1e13, 20, holes)], 2.1)
        (x,), (y,) = (find_modes(stack, 400.0, (0.003, 0.9), phi) for phi in (0, 90))
        assert y.q[0].real / x.q[0].real == pytest.approx(my / 0.15, rel=0.02)


def test_exciton_reflection():
    """A free monolayer reflects (radiative / total width)^2 at resonance, with that total width."""
    radiative, nonradiative, dephasing = 2.43, 1.99, 0.04
    total = radiative + nonradiative + 2 * dephasing
    sheet = exciton(2.09, radiative, nonradiative, dephasing)
    E = np.linspace(2.07, 2.11, 40001)
    R = np.abs(Stack([sheet], 1.0).coefficients(E * 8065.544, 0.0)[3]) ** 2
    assert R.max() == pytest.approx((radiative / total) ** 2, rel=1e-3)
    half = E[R > R.max() / 2]
    assert 1e3 * (half[-1] - half[0]) == pytest.approx(total, rel=5e-3)
    away = exciton(2.09, 0.0, 1.0, background=12, t=0.62).sigma(9000.0, 0.0)
    assert away == pytest.approx(monolayer(12, 0.62).sigma(9000.0, 0.0)[0])
