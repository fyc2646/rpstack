"""Bulk permittivities eps(nu) and sheet conductivities sigma(nu, q).

A bulk material is any callable of nu (cm^-1). The presets are

    hbn    uniaxial, natural-abundance h-BN: Caldwell et al., Nat. Commun. 5, 5221 (2014), Table S1
           (arXiv:1404.0494). The table prints the two axis labels interchanged; the assignment here
           follows its text (in-plane phonon in the upper band).
    h10bn, h11bn, h10b15n, h11b15n   the same crystal with isotopically pure boron (and 15N): arXiv:2611.13319,
           Table 1, where the two 14N rows are quoted from earlier work
    moo3   biaxial alpha-MoO3, x = [100], y = [001], z = [010]: Alvarez-Perez et al., Adv. Mater. 32,
           1908176 (2020), Table 1 (arXiv:1912.06267)
    v2o5   biaxial alpha-V2O5, x = [100], y = [001], z = [010]: Taboada-Gutierrez et al., Nat. Mater. 19, 964
           (2020), Methods (arXiv:2501.08705)
    sic    silicon carbide, isotropic model for 450-5000 cm^-1: Joulain et al., Surf. Sci. Rep. 57, 59 (2005),
           Eq. 22 (arXiv:physics/0504068)
    gold   Drude metal for the infrared: Olmon et al., Phys. Rev. B 86, 235147 (2012), 8.45 eV and 14 fs. Interband
           absorption in the visible is not included.
    sio2   fused silica, 300-1400 cm^-1: 11 Lorentz poles fitted to Franta et al., Proc. SPIE 9890,
           989014 (2016). The Lorentz tails overstate the small loss between the bands.
    si     undoped silicon, 11.7 at all frequencies
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .core import Z0, Sheet

SIGMA0 = 6.085337e-5  # e^2 / (4 hbar), S
EV = 8065.544  # cm^-1 per eV
KB = 8.617333e-5  # eV/K
GAMMA1 = 0.381  # eV, interlayer hopping of bilayer graphene
HBAR_VF = 0.6582120  # eV nm, for v_F = 1e6 m/s


# ---------------------------------------------------------------- bulk models
def phonon(eps_inf, *modes):
    """Polar-phonon model eps_inf * prod (LO^2 - nu^2 - i g nu) / (TO^2 - nu^2 - i g nu).

    modes: tuples (TO, LO, g) in cm^-1.
    """
    def eps(nu):
        out = eps_inf + 0j
        for to, lo, g in modes:
            out = out * (lo**2 - nu**2 - 1j * g * nu) / (to**2 - nu**2 - 1j * g * nu)
        return out
    return eps


def drude(nu_p, gamma, eps_inf=1.0):
    """eps_inf - nu_p^2 / (nu^2 + i gamma nu); nu_p is the unscreened plasma wavenumber (cm^-1)."""
    return lambda nu: eps_inf - nu_p**2 / (nu**2 + 1j * gamma * nu)


def tabulated(nu_table, eps_table):
    """Linear interpolation of measured data; asking for a wavenumber outside the table raises."""
    order = np.argsort(nu_table)
    x, y = np.asarray(nu_table, float)[order], np.asarray(eps_table, complex)[order]

    def eps(nu):
        if np.min(nu) < x[0] or np.max(nu) > x[-1]:
            raise ValueError(f"table covers {x[0]:g}-{x[-1]:g} cm^-1, asked for {np.min(nu):g}-{np.max(nu):g}")
        return np.interp(nu, x, y)
    return eps


_hbn = phonon(4.90, (1360, 1614, 7)), phonon(2.95, (760, 825, 2))
_ISOTOPES = {  # eps_inf, (TO, LO, g) in the plane, then out of the plane
    "h10bn": (phonon(4.72, (1392, 1640, 3.66)), phonon(2.5, (785, 845, 1))),
    "h11bn": (phonon(4.62, (1356, 1610, 3.36)), phonon(3.15, (755, 814, 1))),
    "h10b15n": (phonon(4.38, (1374, 1624, 4.05)), phonon(2.99, (774, 829, 2.68))),
    "h11b15n": (phonon(4.01, (1339, 1582, 4.09)), phonon(2.39, (750, 809, 0.2)))}
_v2o5 = phonon(6.6, (765, 952, 40)), phonon(6.1, (506, 842, 19)), phonon(3.9, (976, 1037, 2.0))
_moo3 = (phonon(5.78, (506.7, 534.3, 49.1), (821.4, 963.0, 6.0), (998.7, 999.2, 0.35)),
         phonon(6.07, (544.6, 850.1, 9.5)),
         phonon(4.47, (956.7, 1006.9, 1.5)))
_SIO2 = ((0.62773, 442.74, 80.0), (0.44428, 457.54, 23.78), (0.01891, 523.0, 80.0), (0.03849, 782.0, 52.43),
         (0.02179, 812.25, 17.81), (0.05954, 1041.59, 12.98), (0.0881, 1055.7, 13.01), (0.108, 1068.51, 13.94),
         (0.12646, 1081.95, 15.95), (0.14328, 1097.23, 21.31), (0.02684, 1182.27, 39.07))
si = 11.7
sic = phonon(6.7, (793, 969, 4.76))
gold = drude(8.45 * EV, 1e15 / (2 * np.pi * 2.99792458e10 * 14))


def hbn(nu):
    return tuple(f(nu) for f in _hbn)


def h10bn(nu):
    return tuple(f(nu) for f in _ISOTOPES["h10bn"])


def h11bn(nu):
    return tuple(f(nu) for f in _ISOTOPES["h11bn"])


def h10b15n(nu):
    return tuple(f(nu) for f in _ISOTOPES["h10b15n"])


def h11b15n(nu):
    return tuple(f(nu) for f in _ISOTOPES["h11b15n"])


def v2o5(nu):
    return tuple(f(nu) for f in _v2o5)


def moo3(nu):
    return tuple(f(nu) for f in _moo3)


def sio2(nu):
    return 2.1918 + sum(s * w**2 / (w**2 - nu**2 - 1j * g * nu) for s, w, g in _SIO2)


# ---------------------------------------------------------------- 2D materials
def monolayer(eps, t, twist=0.0):
    """Sheet for any 2D material known by a permittivity `eps` (as in Layer) and thickness t (nm).

    sigma = -i omega eps0 t (eps - 1). Only the in-plane response is kept.
    """
    def sigma(nu, q):
        e = eps(nu) if callable(eps) else eps
        e = e if isinstance(e, tuple) else (e,)
        xx, yy = e[0], e[1] if len(e) == 3 else e[0]
        s = -2j * np.pi * nu * 1e-7 * t / Z0
        return s * (xx - 1), s * (yy - 1)
    return Sheet(sigma, twist)


def drude_sheet(n, m, gamma, twist=0.0, B=0.0):
    """2D electron gas: density n (cm^-2), effective mass m (electron masses), scattering rate
    gamma (cm^-1). Pass m = (mx, my) for an anisotropic one such as black phosphorus. B is a magnetic field normal to
    the sheet (tesla, positive into the stack), which adds cyclotron motion and a Hall part for electrons."""
    mx, my = m if isinstance(m, tuple) else (m, m)

    def sigma(nu, q):
        weight, a = n * 1.4959987e-15, gamma - 1j * nu  # e^2 / (2 pi c m_e), per cm^2 and cm^-1
        if not B:
            return weight / (mx * a), weight / (my * a)
        wc = 0.9337287 * B / np.sqrt(mx * my)  # cyclotron wavenumber, e B / (2 pi c m)
        s = weight / (a**2 + wc**2)
        return s * a / mx, s * a / my, -s * wc / np.sqrt(mx * my)
    return Sheet(sigma, twist)


def black_phosphorus(n, gamma, holes=False, twist=0.0, B=0.0):
    """Doped monolayer black phosphorus: density n (cm^-2), scattering rate gamma (cm^-1); x is the light, armchair
    direction. Drude response with the masses of T. Low et al., Phys. Rev. Lett. 113, 106802 (2014): 0.15 along x
    and 0.7 (electrons) or 1.0 (holes) along y. Interband absorption is not included. B as in drude_sheet, with the
    opposite sign for holes.
    """
    return drude_sheet(n, (0.15, 1.0 if holes else 0.7), gamma, twist, -B if holes else B)


def exciton(E0, radiative, nonradiative, dephasing=0.0, background=1.0, t=0.62):
    """Exciton resonance of a monolayer semiconductor at energy E0 (eV).

    The rates are in meV: radiative decay in vacuum, nonradiative decay and pure dephasing. background is the
    permittivity without the exciton and t the thickness in nm. The full linewidth of a free monolayer is
    radiative + nonradiative + 2 dephasing (I. Epstein et al., 2D Mater. 7, 035031 (2020), Eq. 1).
    """
    def sigma(nu, q):
        E = np.asarray(nu) / EV
        resonance = 1j * E / E0 * radiative / (1e3 * (E - E0) + 1j * (nonradiative / 2 + dephasing))
        return (resonance - 2j * np.pi * nu * 1e-7 * t * (background - 1)) / Z0
    return Sheet(sigma)


def bilayer_graphene(EF, bias=0.0, gamma=20.0, T=300.0):
    """Bernal-stacked bilayer graphene: Fermi energy EF (eV, from the middle of the gap), scattering rate gamma
    (cm^-1) and temperature T (K, at least 2).

    bias is the potential difference U between the layers (eV). It opens a gap U g1 / sqrt(U^2 + g1^2), where
    g1 = 0.381 eV is the interlayer hopping measured by A. B. Kuzmenko et al., Phys. Rev. B 80, 165406 (2009).
    The q = 0 Kubo conductivity of the four-band model, both layers together as one sheet. Trigonal warping, the
    electron-hole asymmetry and the coupling to the 0.2 eV phonon are left out. v_F = 1e6 m/s.
    """
    if gamma <= 0 or T < 0:
        raise ValueError("bilayer graphene needs gamma > 0 and T >= 0")
    return Sheet(lambda nu, q: _bilayer_conductivity(nu, EF, bias, gamma, KB * max(T, 2.0)))


def _bilayer_bands(p, U):
    """Energies and squared velocities |<m| dH/dp |n>|^2, averaged over directions, at hbar v k = p (eV)."""
    H = np.zeros((len(p), 4, 4))  # basis A1, B1, A2, B2, with B1 above A2
    H[:, [0, 1], [0, 1]], H[:, [2, 3], [2, 3]] = U / 2, -U / 2
    H[:, 1, 2] = H[:, 2, 1] = GAMMA1
    H[:, [0, 1, 2, 3], [1, 0, 3, 2]] = p[:, None]
    E, W = np.linalg.eigh(H)
    Vx, Vy = np.zeros((2, 4, 4), complex)
    Vx[[0, 1, 2, 3], [1, 0, 3, 2]] = 1
    Vy[[0, 2], [1, 3]], Vy[[1, 3], [0, 2]] = -1j, 1j
    return E, np.mean([np.abs(np.swapaxes(W, 1, 2) @ V @ W) ** 2 for V in (Vx, Vy)], axis=0)


def _bilayer_conductivity(nu, EF, U, gamma, kT):
    """sigma = i (e^2 / hbar) g sum_k [ sum_mn (f_m - f_n) |V_mn|^2 / (D (z - D)) - sum_m f'(E_m) |V_mm|^2 / z ],
    with D = E_n - E_m and g = 4 for spin and valley."""
    unique, back = np.unique(nu, return_inverse=True)
    z = (unique + 1j * gamma) / EV
    # Beyond this energy the layers count as decoupled, and their transitions add up to a logarithm.
    top = 4 * (abs(EF) + 25 * kT + z.real.max() + GAMMA1 + abs(U))
    p = top * np.linspace(0, 1, 2001) ** 2
    E = _bilayer_bands(p, U)[0] - EF
    for m, i in np.argwhere(np.diff(np.sign(E.T)) != 0):  # resolve the Fermi edge
        speed = max(abs(E[i + 1, m] - E[i, m]) / (p[i + 1] - p[i]), 0.02)
        p = np.append(p, (p[i] + p[i + 1]) / 2 + 30 * kT / speed * np.linspace(-1, 1, 301))
    p = np.unique(p[(p >= 0) & (p <= top)])

    E, speed2 = _bilayer_bands(p, U)
    f = 0.5 - 0.5 * np.tanh((E - EF) / (2 * kT))
    step = np.diff(p)
    mean = lambda y: (y[1:] + y[:-1]) / 2 * step
    total = sum(np.sum(mean(p * speed2[:, m, m] * f[:, m] * (1 - f[:, m]) / kT)) for m in range(4)) / z
    for m in range(4):
        for n in range(m + 1, 4):
            D = E[:, n] - E[:, m]
            weight = mean(p * speed2[:, m, n] * (f[:, m] - f[:, n]) / np.maximum(D, 1e-9))
            keep = np.flatnonzero(np.abs(weight) > 1e-14)
            for part in np.array_split(keep, len(keep) * len(z) // 2_000_000 + 1):
                total = total + _segment_poles(z[:, None], D[part], D[part + 1]) @ weight[part]
    tail = 2j / np.pi * np.log((2 * top - z) / (2 * top + z))
    return (SIGMA0 * (8j / np.pi * total + tail))[back].reshape(np.shape(nu))[()]


def _segment_poles(z, a, b):
    """Average of 1/(z - D) + 1/(z + D) over D from a to b, exact however sharp the resonance."""
    width, middle = b - a, (a + b) / 2
    narrow = np.abs(width) < 1e-4 * np.abs(z - middle)
    span = np.where(narrow, 1, width)
    exact = (np.log((z - a) / (z - b)) + np.log((z + b) / (z + a))) / span
    return np.where(narrow, 1 / (z - middle) + 1 / (z + middle), exact)


def _fermi(E, EF, kT):
    return np.heaviside(EF - E, 0.5) if kT == 0 else 0.5 - 0.5 * np.tanh((E - EF) / (2 * kT))


def graphene(EF, gamma=20.0, T=300.0, local=True, B=0.0):
    """Graphene with Fermi energy EF (eV), scattering rate gamma (cm^-1) and temperature T (K).

    gamma = 5309 / tau[fs]. local=True is the q = 0 conductivity (intraband + interband). local=False
    keeps the q dependence (random-phase approximation with Mermin's number-conserving damping),
    needed once q approaches omega/v_F; its thermal average is good to about 1 %. v_F = 1e6 m/s.

    B is a magnetic field normal to the sheet (tesla, positive into the stack). It gives the conductivity of the
    Landau levels, all with the same width gamma, including the Hall part. EF is then the chemical potential.
    r_p does not depend on the sign of B; r_ps and r_sp do. With local=False the response along q keeps its q
    dependence, which adds Bernstein modes; the Hall and transverse parts, which barely affect r_p, stay at q = 0.
    """
    if gamma <= 0 or T < 0:
        raise ValueError("graphene needs gamma > 0 and T >= 0")
    kT = KB * T
    if B:
        if local:
            return Sheet(lambda nu, q: _landau_conductivity(nu, EF, gamma, kT, B))
        return Sheet(lambda nu, q: (_landau_nonlocal(nu, q, EF, gamma, kT, B),
                                    *_landau_conductivity(nu, EF, gamma, kT, B)[1:]))

    # Finite T averages the T = 0 result over Fermi energies with weight -df/dE
    # (P. F. Maldague, Surf. Sci. 73, 296 (1978)).
    def local_sigma(nu, q):
        unique, back = np.unique(nu, return_inverse=True)
        z = (unique + 1j * gamma) / EV
        if T == 0:
            weight, inter = abs(EF), np.log((2 * abs(EF) - z) / (2 * abs(EF) + z))
        else:
            weight = 2 * kT * np.logaddexp(EF / (2 * kT), -EF / (2 * kT))
            # The log is singular at 2 mu = hbar omega, so it is integrated exactly over narrow boxes.
            x = np.linspace(-25, 25, 251)
            share = np.diff(1 / (1 + np.exp(-x))) / np.diff(kT * x)
            steps = [_log_integral(z, mu) for mu in EF + kT * x]
            inter = sum(p * (hi - lo) for p, lo, hi in zip(share, steps, steps[1:]))
        return (SIGMA0 / np.pi * (4j * weight / z + 1j * inter))[back].reshape(np.shape(nu))[()]

    levels = _thermal_levels(EF, kT)

    def nonlocal_sigma(nu, q):
        z = (nu + 1j * gamma) / EV
        hvq = _regular(q, z)
        chi = sum(p * _dirac_response(z, hvq, mu) for mu, p in levels)
        return _mermin(nu, hvq, gamma, chi, sum(p * _static_response(hvq, mu) for mu, p in levels))

    return Sheet(local_sigma if local else nonlocal_sigma)


def _thermal_levels(EF, kT):
    """Fermi energies and weights that turn T = 0 results into a thermal average."""
    u, w = np.polynomial.legendre.leggauss(48) if kT > 0 else (np.zeros(1), np.full(1, 2.0))
    return list(zip(np.abs(EF + 2 * kT * np.arctanh(u)), w / 2))


def _regular(q, z):
    """hbar v q, kept above the value where the result equals the local one to 1e-6 and round-off takes over."""
    hvq, least = q * HBAR_VF, 1e-3 * np.abs(z)
    return np.where(np.abs(hvq) < least, least, np.where(np.real(hvq) < 0, -hvq, hvq))


def _mermin(nu, hvq, gamma, chi, static):
    """Conductivity from the density response, with damping that conserves the local number of electrons."""
    g = 1j * gamma / nu
    chi = (1 + g) * chi / (1 + g * chi / static)
    return SIGMA0 * 4j * nu / EV * chi / hvq**2


def _landau_nonlocal(nu, q, EF, gamma, kT, B):
    """Longitudinal conductivity of the Landau levels at finite q, for any broadcasting nu and q.

    From the density response of R. Roldan et al., Phys. Rev. B 80, 085408 (2009),
    chi = (4 / 2 pi l^2) sum (f_a - f_b) |F_ab|^2 2 D / (z^2 - D^2), with the form factors
    F = (G[n-1, n'-1] + s s' G[n, n']) / 2 built from oscillator functions G. Damping conserves the number of
    electrons and relaxes them towards the zero-field compressibility. The result joins the local conductivity in the
    field at q -> 0 and the zero-field nonlocal one at B -> 0.
    """
    nu, q = np.broadcast_arrays(nu, q)
    shape, nu = nu.shape, nu.ravel()
    hvq = _regular(q.ravel(), (nu.min() + 1j * gamma) / EV)
    (nus, i), (qs, j) = np.unique(nu, return_inverse=True), np.unique(hvq, return_inverse=True)
    if len(nus) * len(qs) <= 4 * nu.size + 10_000:  # a map: every nu meets every q
        chi = _landau_response(nus, qs, EF, gamma, kT, B, table=True)[i.ravel(), j.ravel()]
    else:
        chi = np.concatenate([_landau_response(nu[k : k + 4000], hvq[k : k + 4000], EF, gamma, kT, B, table=False)
                              for k in range(0, nu.size, 4000)])
    static = sum(p * _static_response(hvq, mu) for mu, p in _thermal_levels(EF, kT))
    return _mermin(nu, hvq, gamma, chi, static).reshape(shape)[()]


@lru_cache(maxsize=16)
def _landau_transitions(EF, kT, E1, N, reach):
    """Transitions s sqrt(n) -> t sqrt(n + k) with different occupations: arrays n, k, s t, energy and occupation
    difference. The mean index goes up to N, and transitions right at that cut count half."""
    n, k = np.meshgrid(np.arange(N + 1), np.arange(reach + 1), indexing="ij")
    inside = np.where(2 * n + k < 2 * N, 1.0, 0.5) * (2 * n + k <= 2 * N)
    out = []
    for s in (1, -1):
        for t in (1, -1):
            start, end = s * E1 * np.sqrt(n), t * E1 * np.sqrt(n + k)
            share = inside * (_fermi(start, EF, kT) - _fermi(end, EF, kT))
            use = (np.abs(share) > 1e-12) & ((k > 0) | (s < t))  # within one n, count the pair - -> + once
            out.append((n[use], k[use], np.full(use.sum(), s * t), (end - start)[use], share[use]))
    return tuple(np.concatenate(column) for column in zip(*out))


def _landau_response(nu, hvq, EF, gamma, kT, B, table):
    """Density response times (hbar v)^2 (eV): for all pairs of nu and hbar v q if table, else point by point."""
    z = (nu + 1j * gamma) / EV
    E1 = np.sqrt(2 * HBAR_VF**2 * abs(B) / 658.2120)
    x = (hvq / E1) ** 2  # (q l)^2 / 2
    # Cuts move in coarse steps, so that neighboring points share them and differences between points stay smooth.
    coarse = lambda energy: 1.3 ** np.ceil(np.log(energy) / np.log(1.3))
    widest = coarse(np.abs(hvq).max())
    top = 1.3 * coarse(abs(EF) + 14 * kT + z.real.max() + 2 * widest)
    N = int((top / E1) ** 2) + 30
    reach = int(2.5 * widest / E1 * np.sqrt(N) + 14)  # largest useful change of n
    n, k, sign, gap, share = _landau_transitions(EF, kT, E1, N, reach)

    pieces = []
    for c in np.array_split(np.arange(len(hvq)), len(hvq) * N * reach // 6_000_000 + 1):
        # G[n + 1, k] = <n| exp(i q x) |n + k> up to a phase, by upward recursion in n; G[0] = 0 stands for n = -1
        G, orders = np.zeros((N + 2, reach + 1, len(c)), complex), np.arange(reach + 1)[:, None]
        log_factorial = np.concatenate([[0], np.cumsum(np.log(np.arange(1, reach + 1)))])[:, None]
        G[1] = np.exp((orders * np.log(x[c]) - x[c] - log_factorial) / 2)
        for i in range(N):
            G[i + 2] = ((2 * i + 1 + orders - x[c]) * G[i + 1] - np.sqrt(i * (i + orders)) * G[i]) / np.sqrt(
                (i + 1) * (i + 1 + orders))
        rows, piece = z if table else z[c], 0
        for t in np.array_split(np.arange(len(n)), len(n) * max(len(rows), len(c)) // 3_000_000 + 1):
            W = (share[t] * gap[t] / 2)[:, None] * (G[n[t], k[t]] + sign[t][:, None] * G[n[t] + 1, k[t]]) ** 2
            poles = 1 / (rows[:, None] ** 2 - gap[t] ** 2)
            piece = piece + (poles @ W if table else np.sum(poles.T * W, axis=0))
        pieces.append(piece)
    chi = np.concatenate(pieces, axis=-1) * E1**2 / np.pi

    # The transitions beyond the cut are those of undoped graphene, expanded to order q^4. In the coordinates
    # p + p' and p - p' of the two momenta, the cut on the mean index is a cut on p^2 + p'^2.
    if table:
        z, hvq = z[:, None], hvq[None]
    a = 2 * E1 * np.sqrt(N)
    L = np.log((a + z) / (a - z)) / (2 * z)
    q4 = hvq**2 * (1 / (8 * a * (a**2 - z**2)) + (L - 1 / a) / (2 * z**2))
    return chi - hvq**2 / (2 * np.pi) * (L + q4)


def _landau_conductivity(nu, EF, gamma, kT, B):
    """(xx, yy, xy) from the Kubo formula over transitions n -> n+1 between Landau levels +-E1 sqrt(n)
    (V. P. Gusynin et al., J. Phys.: Condens. Matter 19, 026222 (2007)). With F the difference in
    occupation and D that in energy, sigma_xx ~ i z sum F / (D (z^2 - D^2)), sigma_xy ~ sum F / (z^2 - D^2).
    """
    unique, back = np.unique(nu, return_inverse=True)
    z = (unique + 1j * gamma) / EV
    E1 = np.sqrt(2 * HBAR_VF**2 * abs(B) / 658.2120)  # hbar/e = 658.2 T nm^2
    # Levels above every occupied state and photon energy are summed as an integral.
    N = int(((abs(EF) + 25 * kT + 2 * z.real.max()) / E1) ** 2) + 100
    M = E1 * np.sqrt(np.arange(N + 1))

    xx, xy = 0, 0
    for lower, upper in ((M[:-1], M[1:]), (-M[:-1], M[1:]), (M[:-1], -M[1:]), (-M[:-1], -M[1:])):
        F, D = _fermi(lower, EF, kT) - _fermi(upper, EF, kT), upper - lower
        keep = np.flatnonzero(np.abs(F) > 1e-15)
        for part in np.array_split(keep, len(keep) // 2000 + 1):
            pole = 1 / (z[:, None] ** 2 - D[part] ** 2)
            xx, xy = xx + pole @ (F[part] / D[part]), xy + pole @ F[part]
    xx = SIGMA0 / np.pi * 1j * (2 * E1**2 * z * xx + np.log((2 * M[-1] - z) / (2 * M[-1] + z)))
    xy = SIGMA0 / np.pi * 2 * E1**2 * np.sign(B) * xy
    xx, xy = (v[back].reshape(np.shape(nu)) for v in (xx, xy))
    return xx, xx, xy


def _log_integral(z, mu):
    """Integral of log((2|m| - z) / (2|m| + z)) over m from 0 to mu, for Im z > 0."""
    a, b = 2 * abs(mu) - z, 2 * abs(mu) + z
    return np.sign(mu) * (a * np.log(a) - b * np.log(b) + z * (np.log(-z) + np.log(z))) / 2


def _dirac_response(z, hvq, mu):
    """T = 0 density response of graphene times (hbar v_F)^2 (eV), at complex energy z (Im z > 0).

    Closed form on the imaginary axis (Barlas et al., PRL 98, 236601 (2007)) continued to the upper half plane.
    Written so that it also continues off the real q axis through the region of the plasmon.
    """
    def g(x):
        root = np.sqrt(x - 1) * np.sqrt(x + 1)
        return x * root - np.log(x + root)

    x1, x2 = (2 * mu + z) / hvq + 0j, (2 * mu - z) / hvq + 0j
    left = x2.real < 0
    g2 = g(np.where(left, -x2, x2)) + 1j * np.pi * left
    return -2 * mu / np.pi + hvq**2 * (g(x1) - g2) / (4 * np.pi * np.sqrt(z**2 - hvq**2 + 0j))


def _static_response(hvq, mu):
    """_dirac_response at z = 0: flat up to 2 k_F."""
    x = np.where(np.real(hvq) > 2 * mu, 2 * mu / hvq, 0)
    beyond = hvq / 4 * (1 - 2 / np.pi * (np.arcsin(x) + x * np.sqrt(1 - x**2)))
    return -2 * mu / np.pi - np.where(np.real(hvq) > 2 * mu, beyond, 0)
