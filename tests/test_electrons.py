"""Two-dimensional electron systems beyond monolayer graphene, against brute-force sums and closed forms."""

import numpy as np
import pytest
from scipy.special import jv

import rpstack.materials as materials
from rpstack import Stack, bilayer_graphene, black_phosphorus, drude_sheet, find_modes, graphene
from rpstack.materials import EV, GAMMA1, HBAR_VF, KB, SIGMA0, _static_response


def bilayer_brute_force(nu, EF, U, gamma, T, n=900, top=2.4):
    """Kubo formula summed over a square grid of momenta, with a Hamiltonian that keeps its direction dependence."""
    kT, z, h = KB * T, (nu + 1j * gamma) / EV, 2 * top / n

    def H(px, py):
        c, A = px + 1j * py, np.zeros(np.shape(px) + (4, 4), complex)
        A[..., 1, 0] = A[..., 3, 2] = c
        A[..., 0, 1] = A[..., 2, 3] = np.conj(c)
        A[..., 1, 2] = A[..., 2, 1] = GAMMA1
        A[..., [0, 1], [0, 1]], A[..., [2, 3], [2, 3]] = U / 2, -U / 2
        return A

    Vx = (H(np.array(1.0), np.array(0.0)) - H(np.array(-1.0), np.array(0.0))) / 2
    x = -top + h * (np.arange(n) + 0.5)
    total = 0
    for rows in np.array_split(x[x > 0], 12):
        px, py = np.meshgrid(x, rows)
        inside = px**2 + py**2 < top**2
        E, W = np.linalg.eigh(H(px[inside], py[inside]))
        v2 = np.abs(np.conj(np.swapaxes(W, 1, 2)) @ Vx @ W) ** 2
        f = 1 / (1 + np.exp(np.clip((E - EF) / kT, -300, 300)))
        for a in range(4):
            total += 2 * np.sum(v2[:, a, a] * f[:, a] * (1 - f[:, a]) / kT) / z
            for b in set(range(4)) - {a}:
                D = E[:, b] - E[:, a]
                total += 2 * np.sum((f[:, a] - f[:, b]) / D * v2[:, a, b] / (z - D))
    return SIGMA0 * (4j / np.pi**2 * total * h**2 + 2j / np.pi * np.log((2 * top - z) / (2 * top + z)))


@pytest.mark.parametrize("EF, bias, T", [(0.15, 0.0, 300), (0.05, 0.2, 200), (-0.25, 0.1, 300)])
def test_bilayer_matches_a_brute_force_sum(EF, bias, T):
    for nu in (300.0, 1200.0, 3200.0):
        reference = bilayer_brute_force(nu, EF, bias, 150.0, T)
        assert abs(bilayer_graphene(EF, bias, 150.0, T).sigma(nu, 0.0) - reference) < 2e-3 * SIGMA0


def test_neutral_bilayer_closed_form():
    """Absorption of undoped, unbiased bilayer graphene, D. S. L. Abergel and V. I. Fal'ko, Phys. Rev. B 75, 155430
    (2007). It starts at twice the single-layer value and peaks at g1."""
    nu, g = np.linspace(300, 9000, 800), GAMMA1
    E = nu / EV
    exact = (E + 2 * g) / (E + g) + (E - 2 * g) / (E - g) * (E > 2 * g) + 2 * g**2 / E**2 * (E > g)
    smooth = (np.abs(E - g) > 0.05) & (np.abs(E - 2 * g) > 0.05)
    result = bilayer_graphene(0.0, 0.0, gamma=2, T=0).sigma(nu, 0.0).real / SIGMA0
    assert np.allclose(result[smooth], exact[smooth], rtol=3e-3)
    assert 0 < E[np.argmax(result)] - g < 6e-3  # just above the step at g1


def test_bilayer_limits(monkeypatch):
    # Light doping: a parabolic band, whose Drude weight is twice that of a Dirac cone with the same Fermi energy.
    s = bilayer_graphene(0.004, 0.0, gamma=1, T=2).sigma(5.0, 0.0)
    assert s == pytest.approx(SIGMA0 * 4j / np.pi * 2 * 0.004 * EV / (5 + 1j), rel=0.03)
    # A bias opens a gap: no absorption below U g1 / sqrt(U^2 + g1^2), a strong edge above it.
    U = 0.25
    gap = U * GAMMA1 / np.hypot(U, GAMMA1)
    below, above = bilayer_graphene(0.0, U, gamma=0.5, T=20).sigma(np.array([0.95, 1.01]) * gap * EV, 0.0).real
    assert below < 0.05 * SIGMA0 and above > 5 * SIGMA0
    # Electron-hole symmetry, and no gain.
    nu = np.linspace(50, 8000, 300)
    a, b = (bilayer_graphene(EF, 0.1).sigma(nu, 0.0) for EF in (0.2, -0.2))
    assert np.allclose(a, b, rtol=1e-6) and np.all(a.real > 0)
    # Without interlayer hopping: two single layers.
    monkeypatch.setattr(materials, "GAMMA1", 1e-7)
    for EF, T in ((0.2, 300), (0.05, 100)):
        assert np.allclose(bilayer_graphene(EF, 0.0, 20, T).sigma(nu, 0.0), 2 * graphene(EF, 20, T).sigma(nu, 0.0), rtol=2e-3)


def test_bilayer_plasmon_in_a_stack():
    """The sheet works in a stack, and its plasmon is where the conductivity puts it."""
    sheet, nu, es = bilayer_graphene(0.2, gamma=10), 800.0, 2.1
    (mode,) = find_modes(Stack([sheet], es), nu, (5e-3, 0.1))
    expected = 1j * 2 * np.pi * nu * 1e-7 * (1 + es) / (376.730313668 * sheet.sigma(nu, 0.0))
    assert mode.q[0] == pytest.approx(expected, rel=0.03)


# ---------------------------------------------------------------- graphene in a magnetic field at finite q
def landau_brute_force(nu, q, EF, gamma, T, B, N=700):
    """The same response from explicit matrices: a diagonalized Hamiltonian and exp(i q x) as an operator."""
    kT, z = KB * T, (nu + 1j * gamma) / EV
    hvq, E1 = q * HBAR_VF, np.sqrt(2 * HBAR_VF**2 * B / 658.212)
    lower = np.diag(np.sqrt(np.arange(1, N)), 1)
    position, U = np.linalg.eigh(lower + lower.T)  # x = l (a + a+) / sqrt 2
    wave = (U * np.exp(1j * hvq / E1 * position)) @ U.T  # q l / sqrt 2 = hvq / E1
    # Sublattice A holds oscillator states 0..N-2, B holds 0..N-1, which avoids a spurious zero mode at the cut.
    H = np.zeros((2 * N - 1, 2 * N - 1))
    H[: N - 1, N - 1 :] = E1 * lower[: N - 1]
    E, W = np.linalg.eigh(H + H.T)
    density = np.zeros((2 * N - 1, 2 * N - 1), complex)
    density[: N - 1, : N - 1], density[N - 1 :, N - 1 :] = wave[: N - 1, : N - 1], wave
    keep = np.abs(E) < 0.7 * E.max()  # far from the edge of the basis
    E, W = E[keep], W[:, keep]
    F2 = np.abs(W.T @ density @ W) ** 2
    f = 1 / (1 + np.exp(np.clip((E - EF) / kT, -500, 500)))
    chi = E1**2 / np.pi * np.sum((f[:, None] - f) * F2 / (z + E[:, None] - E))
    cut = E.max()
    chi += hvq**2 / (4 * np.pi * z) * np.log((2 * cut - z) / (2 * cut + z))
    u, w = np.polynomial.legendre.leggauss(200)  # zero-field compressibility
    static = sum(y / 2 * _static_response(hvq, abs(EF + 2 * kT * np.arctanh(x))) for x, y in zip(u, w))
    g = 1j * gamma / nu
    return SIGMA0 * 4j * nu / EV * (1 + g) * chi / (1 + g * chi / static) / hvq**2


@pytest.mark.parametrize("EF, T, B", [(0.1, 100, 12.0), (0.0, 300, 7.0), (0.25, 77, 9.0)])
def test_nonlocal_landau_levels_match_explicit_matrices(EF, T, B):
    sheet = graphene(EF, 30.0, T, local=False, B=B)
    for q in (0.02, 0.1, 0.25):  # q l up to about 2.4
        for nu in (150.0, 800.0, 1700.0):
            assert sheet.sigma(nu, q)[0] == pytest.approx(landau_brute_force(nu, q, EF, 30.0, T, B), rel=4e-3)


def test_nonlocal_landau_levels_join_the_other_models():
    nu, q = np.linspace(100, 1500, 8), np.array([0.01, 0.05, 0.12])
    field = graphene(0.1, 20, 100, B=7).sigma(nu, 0.0)
    xx, yy, xy = graphene(0.1, 20, 100, local=False, B=-7).sigma(nu, 1e-4)
    assert np.allclose(xx, field[0], rtol=1e-3) and np.allclose(yy, field[1]) and np.allclose(xy, -field[2])
    weak = [graphene(0.15, 60, 300, local=False, B=B).sigma(nu[:, None], q)[0] for B in (0.6, 0.3)]
    none = graphene(0.15, 60, 300, local=False).sigma(nu[:, None], q)
    far, near = (np.abs(w / none - 1).max() for w in weak)
    assert near < 0.02 and near < 0.4 * far


def test_bernstein_resonances_match_the_classical_theory():
    """High filling: the response of a circular Fermi surface to a wave, which resonates at every multiple of the
    cyclotron frequency with weight J_l(q R)^2, R being the cyclotron radius (I. B. Bernstein, Phys. Rev. 109, 10 (1958))."""
    EF, B, gamma, T = 1.0, 4.0, 4.0, 20.0
    wc = HBAR_VF**2 * B / 658.212 / EF * EV  # cm^-1
    nu = wc * np.array([0.6, 0.97, 1.5, 2.0, 2.5, 3.0, 3.4])
    for qR in (0.8, 2.0):
        q = qR * wc / EV / HBAR_VF
        z, l = nu + 1j * gamma, np.arange(-40, 41)
        chi = -2 * EF / np.pi * (1 - np.sum(jv(l, qR) ** 2 * z[:, None] / (z[:, None] - l * wc), axis=1))
        g = 1j * gamma / nu
        exact = SIGMA0 * 4j * nu / EV * (1 + g) * chi / (1 - g * chi / (2 * EF / np.pi)) / (q * HBAR_VF) ** 2
        result = graphene(EF, gamma, T, local=False, B=B).sigma(nu, q)[0]
        assert np.allclose(result, exact, atol=3e-3 * np.abs(exact).max())


def test_nonlocal_landau_levels_accept_any_arguments():
    """Tables, scattered points and complex momenta give the same analytic function."""
    sheet = graphene(0.1, 20, 200, local=False, B=8)
    rng = np.random.default_rng(1)
    nu, q = rng.uniform(300, 1500, 900), rng.uniform(0.005, 0.2, 900)
    scattered = sheet.sigma(nu, q)[0]
    assert np.allclose(scattered[:3], [sheet.sigma(a, b)[0] for a, b in zip(nu[:3], q[:3])], rtol=1e-5)
    f, z, h = (lambda k: sheet.sigma(700.0, k)[0]), np.array([0.03 + 0.008j, 0.12 - 0.02j]), 1e-6
    assert np.allclose(f(z + h) - f(z - h), (f(z + 1j * h) - f(z - 1j * h)) / 1j, rtol=1e-5)
    assert np.all(sheet.sigma(np.linspace(100, 2000, 60)[:, None], np.linspace(1e-3, 0.3, 40))[0].real > 0)


# ---------------------------------------------------------------- electron gas in a magnetic field
def test_electron_gas_in_a_magnetic_field():
    from scipy.constants import c, e, hbar, m_e
    n, masses, gamma, B, nu = 3e12, (0.15, 0.7), 12.0, 6.0, 40.0
    sheet = drude_sheet(n, masses, gamma, B=B)
    # Newton's equation m dv/dt = -e (E + v x B) - m gamma v for each field direction, J = -n e v, field along z
    rate = 2 * np.pi * c * 100 * (gamma - 1j * nu)
    motion = np.array([[masses[0] * m_e * rate, e * B], [-e * B, masses[1] * m_e * rate]])
    exact = -n * 1e4 * e * np.linalg.solve(motion, -e * np.eye(2))
    xx, yy, xy = sheet.sigma(nu, 0.0)
    assert np.allclose([[xx, xy], [-xy, yy]], exact, rtol=1e-6)
    # Static Hall conductivity of clean electrons, and no field.
    assert drude_sheet(n, 0.2, 1e-4, B=B).sigma(1e-6, 0.0)[2] == pytest.approx(-n * 1e4 * e / B, rel=1e-4)
    assert np.allclose(drude_sheet(n, masses, gamma, B=1e-6).sigma(nu, 0.0)[:2], drude_sheet(n, masses, gamma).sigma(nu, 0.0))
    holes, electrons = black_phosphorus(n, 10, True, B=B).sigma(nu, 0.0), black_phosphorus(n, 10, B=B).sigma(nu, 0.0)
    assert holes[2].imag * electrons[2].imag < 0
    # Highly doped graphene moves like such a gas, with n = E_F^2 / (pi hbar^2 v^2) and m = E_F / v^2.
    EF, field = 0.8, 3.0
    density, mass = (EF * e / (hbar * 1e6)) ** 2 / np.pi * 1e-4, EF * e / 1e12 / m_e
    gas = drude_sheet(density, mass, 10, B=field).sigma(np.array([10.0, 17.0, 40.0]), 0.0)
    levels = graphene(EF, 10, 20, B=field).sigma(np.array([10.0, 17.0, 40.0]), 0.0)
    assert all(np.allclose(a, b, rtol=5e-3) for a, b in zip(gas, levels))
