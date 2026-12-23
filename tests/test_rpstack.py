"""Checks against independent calculations and exact limits."""

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.linalg import expm
from scipy.signal import find_peaks

from rpstack import (Layer, Sheet, Stack, drude, drude_sheet, graphene, hbn, monolayer, moo3, phonon,
                     plot_dispersion, plot_isofrequency, sio2, tabulated)
from rpstack.core import Z0
from rpstack.materials import HBAR_VF, SIGMA0, _dirac_response, _static_response

rng = np.random.default_rng(0)


def rotated(tensor, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return R @ (np.diag(tensor) if np.ndim(tensor) == 1 else tensor) @ R.T


def berreman_reflection(layers, eps_sub, nu, q, phi):
    """Reference: Berreman's 4x4 matrix for (Ex, Hy, Ey, -Hx) and a matrix exponential per layer.
    layers: ("film", (ex, ey, ez), d, twist) or ("sheet", (sxx, syy, sxy), twist). Returns pp, ps, sp, ss."""
    k0 = 2 * np.pi * nu * 1e-7
    kx = q / k0
    M = np.eye(4, dtype=complex)
    for layer in layers:
        if layer[0] == "film":
            e = rotated(layer[1], phi - layer[3])
            D = np.array([[0, 1 - kx**2 / e[2, 2], 0, 0], [e[0, 0], 0, e[0, 1], 0],
                          [0, 0, 0, 1], [e[1, 0], 0, e[1, 1] - kx**2, 0]])
            step = expm(1j * k0 * layer[2] * D)
        else:
            xx, yy, xy = layer[1]
            s = rotated(np.array([[xx, xy, 0], [-xy, yy, 0], [0, 0, 0]]), phi - layer[2])
            step = np.eye(4, dtype=complex)
            step[1, 0], step[1, 2], step[3, 0], step[3, 2] = -Z0 * s[0, 0], -Z0 * s[0, 1], -Z0 * s[1, 0], -Z0 * s[1, 1]
        M = step @ M

    def halfspace(eps, sign):  # columns: unit-|E| p wave and s wave travelling along sign*z
        n, kz = np.sqrt(eps + 0j), np.sqrt(eps - kx**2 + 0j)
        kz = -kz if kz.imag < 0 else kz
        return np.array([[sign * kz / n, 0], [n, 0], [0, 1], [0, sign * kz]])

    inc, ref, out = halfspace(1.0, 1), halfspace(1.0, -1), halfspace(eps_sub, 1)
    r = np.linalg.solve(np.hstack([-M @ ref, out]), M @ inc)[:2]
    return r[0, 0], r[0, 1], r[1, 0], r[1, 1]


@pytest.mark.parametrize("sub", [2.25, -8 + 0.5j])
def test_twisted_biaxial_stack_with_sheets_matches_berreman(sub):
    for _ in range(100):
        nu, phi, t1, t2, t3 = rng.uniform(560, 1150), *rng.uniform(-180, 180, 4)
        q = 2 * np.pi * nu * 1e-7 * 10 ** rng.uniform(-1, 1.7)
        d1, d2, d3 = rng.uniform(1, 60, 3)
        s = (*(rng.uniform(5, 9, 2) + 1j * rng.uniform(-20, 40, 2)) * SIGMA0, complex(*rng.uniform(-4, 4, 2)) * SIGMA0)
        ours = Stack([Layer(moo3, d1, t1), Sheet(s, t3), Layer(hbn, d2), Layer(moo3, d3, t2)], sub)
        ref = berreman_reflection([("film", moo3(nu), d1, t1), ("sheet", s, t3),
                                   ("film", (hbn(nu)[0], *hbn(nu)), d2, 0), ("film", moo3(nu), d3, t2)], sub, nu, q, phi)
        got = ours.coefficients(nu, q, phi)
        assert np.allclose(got, ref, rtol=1e-7, atol=1e-7 * np.abs(ref).max())
        assert got[0] == ours.rp(nu, q, phi)


def test_twisted_films_match_pymoosh():
    """Second reference, when PyMoosh is installed. Transparent films between vacuum half spaces only:
    its mode sorting fails for absorbing or negative permittivities, and its anisotropic solver (4.0.1) applies the
    incidence angle inside the substrate as well."""
    ani = pytest.importorskip("PyMoosh.anisotropic")
    for _ in range(50):
        nu, s, d1, d2 = rng.uniform(560, 1150), rng.uniform(0.05, 0.95), *rng.uniform(30, 1500, 2)
        e1, e2 = rng.uniform(1.5, 8, (2, 3))
        t1, t2, phi = rng.uniform(-90, 90, 3)
        structure = ani.AniStructure([1.0, ani.AniMaterial(list(e1 + 0j)), ani.AniMaterial(list(e2 + 0j)), 1.0], [0, 1, 2, 3],
                                     [0, d1, d2, 0], [0.0, float(np.radians(t1 - phi)), float(np.radians(t2 - phi)), 0.0],
                                     ["z"] * 4, verbose=False)
        ref = np.abs(ani.coefficients_ani(structure, 1e7 / nu, float(np.arcsin(s)))[4:])
        got = np.abs(Stack([Layer(tuple(e1), d1, t1), Layer(tuple(e2), d2, t2)], 1.0).coefficients(
            nu, 2 * np.pi * nu * 1e-7 * s, phi))
        assert np.allclose(np.sort(got[1:3]), np.sort(ref[1:3]), atol=1e-10)
        assert np.allclose(got[[0, 3]], ref[[0, 3]], atol=1e-10)


def test_fresnel_and_brewster():
    nu, n = 1000.0, 1.5
    th = np.radians(37.0)
    k0 = 2 * np.pi * nu * 1e-7
    ct = np.sqrt(1 - (np.sin(th) / n) ** 2)
    pp, ps, sp, ss = Stack([], n**2).coefficients(nu, k0 * np.sin(th))
    assert pp == pytest.approx((n * np.cos(th) - ct) / (n * np.cos(th) + ct))
    assert ss == pytest.approx((np.cos(th) - n * ct) / (np.cos(th) + n * ct))
    assert ps == sp == 0
    assert abs(Stack([], n**2).rp(nu, k0 * np.sin(np.arctan(n)))) < 1e-12
    assert Stack([], drude(1e6, 1.0)).rp(nu, 5 * k0) == pytest.approx(1, abs=2e-2)  # metal: +1


def test_lossless_stack_conserves_energy():
    """Total reflection from a vacuum half space through transparent twisted films: unitary."""
    nu, k0 = 1000.0, 2 * np.pi * 1e-4
    hall = Sheet((8j * SIGMA0, 3j * SIGMA0, 5 * SIGMA0), 35)  # reactive sheet with a real Hall part: no absorption
    stack = Stack([Layer((3.0, 5.0, 2.0), 700, 20), hall, Layer((6.0, 2.0, 4.0), 900, -50)], 1.0, superstrate=4.0)
    for q in k0 * np.linspace(1.05, 1.95, 7):
        pp, ps, sp, ss = stack.coefficients(nu, q, 13.0)
        J = np.array([[pp, ps], [sp, ss]])
        assert abs(ps) > 1e-3
        assert np.allclose(J.conj().T @ J, np.eye(2), atol=1e-9)


def test_hbn_modes_match_quasistatic_dispersion():
    """Film modes of a uniaxial slab: q d = -psi [atan(1/(ex psi)) + atan(es/(ex psi)) + pi l],
    psi = sqrt(ez/ex)/i (S. Dai et al., Science 343, 1125 (2014))."""
    d, es = 20.0, 2.1
    axes = [phonon(e, (to, lo, 0.05)) for e, to, lo in ((4.9, 1360, 1614), (2.95, 760, 825))]
    stack = Stack([Layer(lambda nu: tuple(f(nu) for f in axes), d)], es)
    q = np.linspace(0.05, 0.6, 550001)  # far above k0 = 0.01, where retardation is negligible
    for nu in (790.0, 1450.0, 1550.0):
        ex, ez = (f(nu).real for f in axes)
        psi = -1j * np.sqrt(ez / ex + 0j)
        modes = -(psi * (np.arctan(1 / (ex * psi)) + np.arctan(es / (ex * psi)) + np.pi * np.arange(-9, 10))).real / d
        modes = np.sort(modes[(modes > 0.055) & (modes < 0.595)])
        peaks = q[find_peaks(stack.rp(nu, q).imag, prominence=0.01)[0]]
        peaks = peaks[(peaks > 0.055) & (peaks < 0.595)]
        assert len(modes) >= 2 and len(peaks) == len(modes)
        assert np.allclose(peaks, modes, rtol=5e-3)


def test_quasistatic_limit():
    """retarded=False is the limit of the full solution for large q / k0, with an error of order (k0 / q)^2, and
    matches the closed form of a graphene-covered film."""
    stack = Stack([graphene(0.4), Layer(moo3, 4, 20), Sheet((1e-5 + 1e-4j, 2e-5 + 3e-5j, 4e-5), 50), Layer(hbn, 3)],
                  Layer(moo3, np.inf, 70), superstrate=1.7)
    nu, phi = np.array([[300.0], [900.0], [1450.0]]), 33.0
    q = np.array([0.5, 1.0, 2.0])
    error = np.abs(stack.rp(nu, q, phi) - stack.rp(nu, q, phi, retarded=False))
    assert error.max() < 2e-2 and np.all(error[:, 2] < 0.35 * error[:, 1])
    nu, q, es = 1000.0, np.array([0.03, 0.1]), 2.1
    ex, ez = hbn(nu)
    e, beta = np.sqrt(ex * ez), np.sqrt(ex / ez)
    if (ez * beta / e).real < 0:
        e = -e
    sheet = 1j * q * Z0 * graphene(0.4).sigma(nu, 0) / (2 * np.pi * nu * 1e-7)
    film = e * (es + e * np.tanh(q * beta * 20)) / (e + es * np.tanh(q * beta * 20))
    expected = 1 - 2 / (1 + sheet + film)
    assert np.allclose(Stack([graphene(0.4), Layer(hbn, 20)], es).rp(nu, q, retarded=False), expected, rtol=1e-12)
    # Broadcasting, zero momentum, and analytic in q
    assert Stack([Layer(hbn, 20)], es).rp(nu, 0.0, retarded=False) == pytest.approx((es - 1) / (es + 1), rel=1e-12)
    assert stack.rp(nu, q[:, None], np.arange(3.0), retarded=False).shape == (2, 3)
    f, z, h = (lambda k: stack.rp(1450.0, k, phi, retarded=False)), np.array([0.05, 0.2]) * np.exp(-0.3j), 1e-6
    assert np.allclose(f(z + h) - f(z - h), (f(z + 1j * h) - f(z - 1j * h)) / 1j, rtol=1e-5)
    assert np.isfinite(stack.rp(1450.0, np.array([1e-4, 5.0, 1e4]) * np.exp(-0.3j), retarded=False)).all()


def test_large_q_thick_layers_and_light_line_are_finite():
    nu = np.linspace(500, 1700, 50)[:, None]
    q = np.concatenate([[0], np.geomspace(1e-6, 1e3, 200)])
    r = Stack([graphene(0.3), Layer(moo3, 1e4, 30), Layer(hbn, 1e5), Layer(moo3, 0)], sio2).rp(nu, q, 10.0)
    assert np.isfinite(r).all()
    assert r[:, q > 0.1].imag.min() > -1e-12
    k0 = 2 * np.pi * 1e-4
    assert np.isfinite(Stack([Layer(2.0, 100)], 1.0).rp(1000.0, k0 * np.sqrt([1.0, 2.0]))).all()


def test_rotation_and_reduction():
    a = Stack([Layer(moo3, 50, 20), Layer(moo3, 80, 75)], Layer(moo3, np.inf, 5)).rp(900.0, 0.02, 33.0)
    b = Stack([Layer(moo3, 50, 30), Layer(moo3, 80, 85)], Layer(moo3, np.inf, 15)).rp(900.0, 0.02, 43.0)
    assert a == pytest.approx(b, rel=1e-10)
    sheet = Stack([graphene(0.4), Layer(moo3, 50, 20)], 2.0)  # every broadcasting shape gives the same numbers
    nu, q = np.array([890.0, 910.0]), np.array([0.01, 0.02])
    grid = sheet.rp(nu[:, None], q, 12.0)
    assert grid.shape == (2, 2)
    assert np.allclose(grid[0], sheet.rp(nu[0], q, 12.0), rtol=1e-12)
    assert np.allclose(grid[:, 1], sheet.rp(nu, q[1], 12.0), rtol=1e-12)
    assert np.allclose(grid[1, 1], sheet.rp(nu[1], q[1], np.full((3, 2), 12.0)), rtol=1e-12)
    split = Stack([Layer(moo3, 20, 20), Layer(moo3, 30, 20)], 2.0).rp(900.0, 0.02)
    assert split == pytest.approx(Stack([Layer(moo3, 50, 20)], 2.0).rp(900.0, 0.02), rel=1e-10)


def test_lossless_hyperbolic_substrate_takes_the_outgoing_wave():
    for eps in ((-3.0, 2.0), (3.0, -2.0)):
        lossy = tuple(e + 1e-7j for e in eps)
        assert Stack([], eps).rp(1000.0, 0.01) == pytest.approx(Stack([], lossy).rp(1000.0, 0.01), rel=1e-5)
        assert Stack([], eps).rp(1000.0, 0.01).imag > 0


def test_graphene_local_limits():
    s = graphene(0.4, gamma=1, T=0).sigma
    assert s(1.5 * 8065.544, 0.0).real == pytest.approx(SIGMA0, rel=1e-2)  # universal absorption
    nu, gamma = 300.0, 20.0  # Drude weight, low frequency
    drude_part = 4j * SIGMA0 * 0.4 * 8065.544 / (np.pi * (nu + 1j * gamma))
    assert graphene(0.4, gamma).sigma(nu, 0.0) == pytest.approx(drude_part, rel=5e-3)
    hot = 4j * SIGMA0 / np.pi * 2 * 8.617333e-5 * 300 * np.log(2) * 8065.544 / (50 + 5j)  # thermal carriers at E_F = 0
    inter = SIGMA0 * np.tanh(50 / 8065.544 / (4 * 8.617333e-5 * 300))
    assert graphene(0.0, 5, 300).sigma(50.0, 0.0) == pytest.approx(hot + inter, rel=2e-2)


def test_dirac_response_matches_the_lindhard_integral():
    """chi(q, z) = (4/A) sum_k sum_ss' (f_sk - f_s'k+q)/(z + E_sk - E_s'k+q) F_ss', at T = 0, from the
    integral over the added carriers plus the undoped part -q^2/(4 sqrt(q^2 - z^2)) (hbar v_F = 1)."""
    mu = 0.4
    for z, k in ((0.15 + 0.03j, 0.3), (0.5 + 0.05j, 0.2), (0.2 + 0.02j, 1.1), (0.0 + 0.05j, 0.9)):
        def term(p, a, zz):
            e = np.sqrt(p * p + k * k + 2 * p * k * np.cos(a))
            cos = (p + k * np.cos(a)) / e if e > 0 else 1.0
            return p * ((1 + cos) / 2 / (zz + p - e) + (1 - cos) / 2 / (zz + p + e))
        total = 0
        for zz in (z, -z):
            p, wp = np.polynomial.legendre.leggauss(300)
            a, wa = np.polynomial.legendre.leggauss(600)
            p, wp, a, wa = mu * (p + 1) / 2, wp * mu / 2, np.pi * (a + 1), wa * np.pi
            P, A = np.meshgrid(p, a, indexing="ij")
            total += np.einsum("i,j,ij->", wp, wa, np.vectorize(term)(P, A, zz)) * 4 / (4 * np.pi**2)
        reference = total - k**2 / (4 * np.sqrt(k**2 - z**2 + 0j))
        assert _dirac_response(z, k, mu) == pytest.approx(reference, rel=2e-3)


def test_static_dirac_response():
    """Static screening is flat, -2 mu/pi, up to 2 k_F and then continuous with z -> i0."""
    mu = 0.4
    for k in (0.1, 0.5, 0.79):
        assert _static_response(k, mu) == pytest.approx(-2 * mu / np.pi, rel=1e-12)
    for k in (0.5, 0.9, 2.0):
        assert _static_response(k, mu) == pytest.approx(_dirac_response(1e-8j, k, mu), rel=1e-6)


def test_graphene_thermal_average():
    """Interband conductivity from its Kubo integral, close to and away from hbar omega = 2 E_F."""
    EF, T, gamma = 0.1, 300.0, 2.0
    kT = 8.617333e-5 * T
    H = lambda e: (np.tanh((e + EF) / (2 * kT)) + np.tanh((e - EF) / (2 * kT))) / 2
    for nu in (400.0, 1613.0, 3000.0):
        z = (nu + 1j * gamma) / 8065.544
        e = np.concatenate([np.linspace(0, 1.0, 2_000_001)[:-1], np.geomspace(1.0, 1e5, 200_001)])
        inter = 4j * z / np.pi * trapezoid(H(e) / (z**2 - 4 * e**2), e)
        intra = 4j / (np.pi * z) * 2 * kT * np.log(2 * np.cosh(EF / (2 * kT)))
        assert graphene(EF, gamma, T).sigma(nu, 0.0) == pytest.approx(SIGMA0 * (intra + inter), rel=1e-3)


def test_landau_conductivity_matches_a_diagonalized_hamiltonian():
    """Kubo sum with numerical eigenstates of H = E1 [[0, a], [a+, 0]] in a harmonic-oscillator basis."""
    B, EF, gamma, T, N = 12.0, 0.15, 40.0, 150.0, 400
    E1, kT = np.sqrt(2 * HBAR_VF**2 * B / 658.212), 8.617333e-5 * T
    lowering = np.diag(np.sqrt(np.arange(1, N)), 1)[: N - 1]  # sublattice A: |0..N-2>, B: |0..N-1>
    zero = np.zeros
    H = E1 * np.block([[zero((N - 1, N - 1)), lowering], [lowering.T, zero((N, N))]])
    E, U = np.linalg.eigh(H)
    hop = np.block([[zero((N - 1, N - 1)), np.eye(N - 1, N)], [zero((N, 2 * N - 1))]])  # |A><B|
    vx, vy = (U.T @ v @ U for v in (hop + hop.T, -1j * (hop - hop.T)))
    f = 1 / (1 + np.exp(np.clip((E - EF) / kT, -500, 500)))
    D = E - E[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(np.abs(D) > 1e-9, (f[:, None] - f) / D, 0)
    for nu in (200.0, 800.0, 1500.0):
        z = (nu + 1j * gamma) / 8065.544
        # i hbar e^2 v^2 (4 / 2 pi l^2) sum: spin and valley 4, one orbital per 2 pi l^2, E1^2 = 2 (hbar v / l)^2
        kubo = lambda a, b: 1j * SIGMA0 * 4 / np.pi * E1**2 * np.sum(weight * a * b.T / (z - D))
        xx, yy, xy = graphene(EF, gamma, T, B=B).sigma(nu, 0.0)
        cut = E1 * np.sqrt(N - 1)  # the finite basis misses transitions above this energy
        tail = 1j / np.pi * SIGMA0 * np.log((2 * cut - z) / (2 * cut + z))
        assert xx == yy == pytest.approx(kubo(vx, vx) + tail, rel=1e-4)
        assert xy == pytest.approx(kubo(vx, vy), rel=1e-4)


def test_landau_conductivity_limits():
    # Zero field, in-line with the local model.
    assert graphene(0.3, 30, B=0.2).sigma(900.0, 0.0)[0] == pytest.approx(graphene(0.3, 30).sigma(900.0, 0.0), rel=1e-4)
    # Quantum Hall plateaus, 2 e^2/h = 4 SIGMA0/pi: 1, 3, 5. Electrons, field along z: sigma_xy < 0.
    for EF, plateau in ((0.05, 1), (0.13, 3), (0.18, 5), (-0.13, -3)):
        for B in (10.0, -10.0):
            xy = graphene(EF, 0.02, 0, B=B).sigma(0.01, 0.0)[2]
            assert xy == pytest.approx(-np.sign(B) * plateau * 4 * SIGMA0 / np.pi, rel=1e-5)
    # Classical cyclotron motion at high filling, cyclotron energy E1^2 / (2 E_F).
    # (Cold, since the cyclotron mass depends on energy and heat smears the resonance.)
    EF, B, gamma, nu = 0.4, 5.0, 10.0, np.array([20.0, 66.0, 150.0])
    wc = 2 * HBAR_VF**2 * B / 658.212 / (2 * EF) * 8065.544
    z, D = nu + 1j * gamma, 4 * SIGMA0 * EF * 8065.544 / np.pi
    xx, _, xy = graphene(EF, gamma, 30, B=B).sigma(nu, 0.0)
    assert np.allclose(xx, 1j * D * z / (z**2 - wc**2), rtol=0.01)
    assert np.allclose(xy, D * wc / (z**2 - wc**2), rtol=0.01)
    # Undoped graphene absorbs at the 0 -> 1 Landau transition.
    nu = np.linspace(600, 1200, 6001)
    absorption = graphene(0.0, 10, 10, B=10).sigma(nu, 0.0)[0].real
    assert nu[np.argmax(absorption)] == pytest.approx(np.sqrt(2 * HBAR_VF**2 * 10 / 658.212) * 8065.544, rel=1e-3)


def test_field_reversal():
    up, down = (Stack([graphene(0.2, B=b), Layer(moo3, 60, 20)], sio2).coefficients(900.0, 0.015, 40.0) for b in (9, -9))
    bare = Stack([graphene(0.2, B=9)], 2.0).coefficients(900.0, 0.01)
    assert up[0] == pytest.approx(down[0], rel=1e-9) and up[3] == pytest.approx(down[3], rel=1e-9)
    assert abs(up[1] - down[1]) > 1e-3 * abs(up[1])
    assert abs(bare[1]) > 0
    with pytest.raises(ValueError, match="local"):
        graphene(0.2, local=False, B=5)


def test_nonlocal_graphene_reduces_to_local():
    a, b = graphene(0.4, local=False), graphene(0.4)
    assert a.sigma(1000.0, 1e-4) == pytest.approx(b.sigma(1000.0, 1e-4), rel=2e-3)
    assert a.sigma(1000.0, 1e-7) == pytest.approx(a.sigma(1000.0, 2e-4), rel=1e-3)
    q = 0.6 * (1000 / 8065.544) / HBAR_VF
    assert abs(a.sigma(1000.0, q) / b.sigma(1000.0, q) - 1) > 0.2


def test_sheet_plasmon_position():
    nu, stack = 1200.0, Stack([graphene(0.4, gamma=2)], 4.0)
    q = np.linspace(0.02, 0.1, 80001)
    k0 = 2 * np.pi * nu * 1e-7
    expected = (1j * k0 * 5.0 / (Z0 * graphene(0.4, gamma=2).sigma(nu, 0.0))).real
    assert q[np.argmax(stack.rp(nu, q).imag)] == pytest.approx(expected, rel=2e-3)


def test_monolayer_is_the_thin_film_limit():
    eps, t = (-20 + 2j, 5 + 1j, 1e9), 1e-3  # eps_z -> inf removes the out-of-plane response a sheet lacks
    film = Stack([Layer(eps, t, 25)], 2.0).rp(1000.0, 0.03, 10.0)
    assert Stack([monolayer(eps, t, 25)], 2.0).rp(1000.0, 0.03, 10.0) == pytest.approx(film, rel=1e-3)


def test_drude_sheet():
    from scipy.constants import c, e, m_e
    nu, gamma, n = 500.0, 30.0, 1e13
    s = drude_sheet(n, (0.15, 0.7), gamma).sigma(nu, 0.0)
    w = 2 * np.pi * c * 100
    for value, m in zip(s, (0.15, 0.7)):
        assert value == pytest.approx(1j * n * 1e4 * e**2 / (m * m_e) / (w * (nu + 1j * gamma)), rel=1e-5)


def test_material_presets():
    ex, ez = hbn(1500.0)
    assert ex.real < 0 < ez.real
    ex, ez = hbn(800.0)
    assert ez.real < 0 < ex.real
    x, y, z = moo3(900.0)
    assert x.real < 0 < y.real and z.real > 0
    assert sio2(1e-3).real == pytest.approx(3.895, abs=5e-3)
    for m in (hbn, moo3):
        assert all((np.imag(v) >= 0).all() for v in m(np.linspace(300, 2000, 500)))


def test_tabulated():
    t = tabulated([1000, 900, 1100], [2 + 1j, 1 + 0j, 3 + 2j])
    assert t(950.0) == pytest.approx(1.5 + 0.5j)
    with pytest.raises(ValueError, match="table covers"):
        t(np.array([950.0, 1200.0]))


def test_bad_input():
    with pytest.raises(TypeError, match="Layer"):
        Stack([(hbn, 30)], 1.0)
    with pytest.raises(ValueError, match="thickness"):
        Layer(hbn, -1)
    with pytest.raises(ValueError, match="substrate"):
        Stack([Layer(hbn, np.inf)], 1.0)
    with pytest.raises(ValueError, match="isotropic"):
        Stack([], 1.0, superstrate=hbn).rp(900.0, 0.01)
    with pytest.raises(ValueError, match="positive"):
        Stack([], 2.0).rp(0.0, 0.01)
    with pytest.raises(ValueError, match="gamma"):
        graphene(0.4, gamma=0)
    with pytest.warns(UserWarning, match="gain"):
        Stack([], 2 - 0.1j).rp(900.0, 0.01)


def test_plots():
    import matplotlib
    matplotlib.use("Agg")
    stack = Stack([graphene(0.4), Layer(moo3, 100)], sio2)
    nu, q = np.linspace(800, 1000, 21), np.linspace(1e-3, 0.05, 31)
    mesh = plot_dispersion(stack, nu, q, phi=90).collections[0]
    assert np.allclose(np.ravel(mesh.get_array()), stack.rp(nu[:, None], q, 90).imag.ravel())
    ax = plot_isofrequency(stack, 900.0, 0.05, n=41)
    assert ax.get_xlabel().startswith("$q_x$")
