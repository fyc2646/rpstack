"""Mode finder, against exact dispersion relations and methods that share no code with it."""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import brentq

from rpstack import Layer, Sheet, Stack, drude, find_modes, graphene, hbn, moo3, phonon, sio2
from rpstack.core import Z0
from test_rpstack import rotated


def modal_determinant(layers, eps_sub, nu, q, phi=0.0):
    """Zero when outgoing waves alone satisfy Maxwell's equations. Built from Berreman matrices; free of poles in q.
    layers: ("film", (ex, ey, ez), d, twist) or ("sheet", (sxx, syy, sxy), twist). q is an array."""
    k0 = 2 * np.pi * nu * 1e-7
    kx, zero, one = q / k0, np.zeros_like(q), np.ones_like(q)
    M = np.broadcast_to(np.eye(4, dtype=complex), (len(q), 4, 4))
    for layer in layers:
        if layer[0] == "film":
            e = rotated(layer[1], phi - layer[3])
            D = np.array([[zero, 1 - kx**2 / e[2, 2], zero, zero], [e[0, 0] * one, zero, e[0, 1] * one, zero],
                          [zero, zero, zero, one], [e[1, 0] * one, zero, e[1, 1] - kx**2, zero]])
            step = expm(1j * k0 * layer[2] * np.moveaxis(D, -1, 0))
        else:
            xx, yy, xy = layer[1]
            s = rotated(np.array([[xx, xy, 0], [-xy, yy, 0], [0, 0, 0]]), phi - layer[2])
            step = np.eye(4, dtype=complex)
            step[1, 0], step[1, 2], step[3, 0], step[3, 2] = -Z0 * s[0, 0], -Z0 * s[0, 1], -Z0 * s[1, 0], -Z0 * s[1, 1]
        M = step @ M

    def outgoing(eps, sign):
        kz = np.sqrt(eps - kx**2 + 0j)
        kz = np.where(kz.imag < 0, -kz, kz)
        return np.moveaxis(np.array([[sign * kz, zero], [eps * one, zero], [zero, one], [zero, sign * kz]]), -1, 0)

    return np.linalg.det(np.concatenate([M @ outgoing(1.0, -1), outgoing(eps_sub, 1)], axis=2))


def count_zeros(f, left, right, height, points=1500):
    """Number of zeros of an analytic f in a rectangle, from the winding of its phase."""
    x, y = np.linspace(left, right, points), np.linspace(-height, height, points)
    path = np.concatenate([x - 1j * height, right + 1j * y, x[::-1] + 1j * height, left - 1j * y])
    turns = np.angle(np.roll(values := f(path), -1) / values)
    assert np.abs(turns).max() < 1.5  # the path is sampled finely enough
    return round(turns.sum() / (2 * np.pi))


HALL = (2e-5 + 3e-4j, 1e-5 + 1e-4j, 6e-5 + 0j)
STACKS = {  # name: (stack, layers for the reference at nu, frequencies, range, height, phi)
    "hBN": (Stack([Layer(hbn, 30)], 2.1), lambda nu: [("film", (hbn(nu)[0], *hbn(nu)), 30, 0)],
            (785, 805, 1385, 1420, 1500, 1580), (0.02, 0.2), 0.014, 0),
    "graphene on hBN": (Stack([graphene(0.4), Layer(hbn, 30)], 2.1),
                        lambda nu: [("sheet", (graphene(0.4).sigma(nu, 0),) * 2 + (0,), 0), ("film", (hbn(nu)[0], *hbn(nu)), 30, 0)],
                        (720, 1000, 1200, 1390, 1450, 1600), (0.02, 0.2), 0.014, 0),
    "twisted": (Stack([Layer(moo3, 100, 10), Layer(moo3, 80, 75)], 2.1),
                lambda nu: [("film", moo3(nu), 100, 10), ("film", moo3(nu), 80, 75)], (700, 860, 900, 930, 970, 985), (0.01, 0.06), 0.007, 25),
    "Hall sheet": (Stack([Sheet(HALL, 15), Layer(moo3, 60, 40)], 2.1),
                   lambda nu: [("sheet", HALL, 15), ("film", moo3(nu), 60, 40)], (700, 840, 860, 880, 940, 990, 1100), (0.01, 0.2), 0.014, 70),
}


@pytest.mark.parametrize("name", STACKS)
def test_finds_every_mode(name):
    """As many modes as the phase winding of the reference determinant counts, all of them zeros of it."""
    stack, layers, frequencies, (left, right), height, phi = STACKS[name]
    total = 0
    for nu in frequencies:
        f = lambda q: modal_determinant(layers(nu), 2.1, nu, q, phi)
        q = np.array([m.q[0] for m in find_modes(stack, nu, (left, right), phi) if abs(m.q[0].imag) < height])
        assert len(q) == count_zeros(f, left, right, height), nu
        for root in q:
            nearby = np.abs(f(root * np.array([1, 1 + 1e-4, 1 - 1e-4, 1 + 1e-4j])))
            assert nearby[0] < 1e-3 * nearby[1:].min()  # so the root is right to about 1e-7
        total += len(q)
    assert total >= 8


def test_surface_plasmon_of_a_metal():
    """Exact, with retardation: q = k0 sqrt(eps / (1 + eps)); also its group velocity."""
    metal = drude(5000, 40)
    nu = np.linspace(1500, 3300, 181)
    k0 = 2 * np.pi * nu * 1e-7
    exact = k0 * np.sqrt(metal(nu) / (1 + metal(nu)))
    (mode,) = find_modes(Stack([], metal), nu, (1.0001 * k0[0], 3 * k0[-1]))
    assert np.allclose(mode.nu, nu) and np.allclose(mode.q, exact, rtol=1e-9)
    assert np.allclose(mode.wavelength, 2 * np.pi / exact.real) and np.allclose(mode.propagation_length, 1 / exact.imag)
    assert np.allclose(mode.quality, exact.real / exact.imag)
    fine = 1e-4
    slope = lambda n: (n * np.sqrt(metal(n) / (1 + metal(n)))).real
    velocity = 2 * fine / (slope(nu + fine) - slope(nu - fine))
    assert np.allclose(mode.group_velocity[2:-2], velocity[2:-2], rtol=2e-3)


def test_dielectric_waveguide_with_retardation():
    """TM modes of a lossless slab in vacuum on glass, from the textbook transcendental equation."""
    n1, n2, n3, d, nu = 1.0, 3.4, 1.45, 1500.0, 5000.0
    k0 = 2 * np.pi * nu * 1e-7

    def mismatch(n, m):
        inside, below, above = np.sqrt(n2**2 - n**2), np.sqrt(n**2 - n3**2), np.sqrt(n**2 - n1**2)
        return k0 * d * inside - np.arctan(n2**2 * below / (n3**2 * inside)) - np.arctan(n2**2 * above / (n1**2 * inside)) - m * np.pi

    exact = [brentq(mismatch, n3 + 1e-12, n2 - 1e-12, args=(m,)) for m in range(9)
             if mismatch(n3 + 1e-12, m) * mismatch(n2 - 1e-12, m) < 0]
    modes = find_modes(Stack([Layer(n2**2, d)], n3**2), nu, (1.001 * n3 * k0, n2 * k0))
    found = np.sort([m.q[0].real / k0 for m in modes])
    assert len(exact) >= 4
    assert np.allclose(found, np.sort(exact), rtol=1e-9)
    assert all(abs(m.q[0].imag) < 1e-10 * k0 for m in modes)


def test_graphene_plasmon():
    """Drude graphene far from the light line: q = i k0 (1 + es) / (Z0 sigma), so Im q / Re q = gamma / nu."""
    nu, gamma, es = np.linspace(400, 1200, 41), 25.0, 3.0
    sigma = lambda n, q: 2.4e-1j / (n + 1j * gamma)
    (mode,) = find_modes(Stack([Sheet(sigma)], es), nu, (4e-3, 0.3))
    k0 = 2 * np.pi * mode.nu * 1e-7
    # Retardation: eps1/K1 + es/K2 = i Z0 sigma / k0 with K = sqrt(q^2 - eps k0^2)
    q = mode.q
    exact = 1 / np.sqrt(q**2 - k0**2) + es / np.sqrt(q**2 - es * k0**2) - Z0 * sigma(mode.nu, 0) / (1j * k0) * 1
    assert np.abs(exact * q).max() < 1e-8
    assert np.allclose(mode.quality[-10:], mode.nu[-10:] / gamma, rtol=0.02)


@pytest.mark.parametrize("name, stack, nu, search, phi", [
    ("nonlocal graphene", Stack([graphene(0.3, 15, 300, local=False), Layer(hbn, 5)], 2.1), 1000.0, (0.02, 0.14), 0),
    ("acoustic plasmon", Stack([graphene(0.1, 10, 50, local=False), Layer(3.0, 1)], drude(7e4, 200)), 600.0, (0.03, 0.15), 0),
    ("magnetic field", Stack([graphene(0.0, 15, 100, B=7), Layer(hbn, 30)], sio2), 900.0, (0.008, 0.09), 0),
    ("backward waves", Stack([Layer(hbn, 30)], 2.1), 795.0, (0.02, 0.3), 0),
    ("biaxial substrate", Stack([graphene(0.3), Layer(2.0, 20)], Layer(moo3, np.inf, 30)), 1100.0, (0.01, 0.15), 50)])
def test_poles_match_a_fit_on_the_real_axis(name, stack, nu, search, phi):
    """Poles of a rational fit (AAA) to r_p at real momenta only, which needs no complex momentum."""
    AAA = getattr(pytest.importorskip("scipy.interpolate"), "AAA", None)
    if AAA is None:
        pytest.skip("needs SciPy 1.15")
    q = np.linspace(search[0] * 0.8, search[1] * 1.2, 1500)
    fitted = AAA(q, stack.rp(nu, q, phi), rtol=1e-11).poles()
    modes = [m.q[0] for m in find_modes(stack, nu, search, phi) if abs(m.q[0].imag) < 0.15 * m.q[0].real]
    assert modes
    for root in modes:
        assert np.abs(fitted - root).min() < 1e-6 * abs(root)


def test_branches_are_continuous_and_signed():
    nu = np.linspace(765, 1605, 169)
    modes = find_modes(Stack([Layer(hbn, 30)], 2.1), nu, (5e-3, 0.12))
    lower = [m for m in modes if m.nu[-1] < 830 and len(m.nu) > 2]
    upper = [m for m in modes if m.nu[0] > 1350 and len(m.nu) > 2]
    assert lower and upper
    assert all((m.q.imag < 0).all() and (m.group_velocity < 0).all() for m in lower)  # backward waves
    assert all((m.q.imag > 0).all() and (m.group_velocity > 0).all() for m in upper)
    for m in modes:
        assert np.allclose(np.diff(m.nu), nu[1] - nu[0])  # no gaps
    # The same branch on a finer grid passes through the same points.
    fine = find_modes(Stack([Layer(hbn, 30)], 2.1), np.linspace(765, 1605, 337), (5e-3, 0.12))
    longest, finer = max(upper, key=lambda m: len(m.nu)), max((m for m in fine if m.nu[0] > 1350), key=lambda m: len(m.nu))
    common = np.isin(np.round(finer.nu, 6), np.round(longest.nu, 6))
    assert np.allclose(finer.q[common], longest.q[-common.sum():], rtol=1e-8)


def test_search_input():
    stack = Stack([graphene(0.4)], 2.0)
    assert np.isnan(find_modes(stack, 900.0, (0.01, 0.1))[0].group_velocity).all()
    assert find_modes(Stack([], 2.0), [900.0, 950.0], (0.01, 0.1)) == []
    with pytest.raises(ValueError, match="qmin"):
        find_modes(stack, 900.0, (0.0, 0.1))
    with pytest.raises(ValueError, match="increase"):
        find_modes(stack, [900.0, 800.0], (0.01, 0.1))
