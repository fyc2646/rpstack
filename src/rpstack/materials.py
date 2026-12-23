"""Bulk permittivities eps(nu) and sheet conductivities sigma(nu, q).

A bulk material is any callable of nu (cm^-1). The presets are

    hbn    uniaxial, natural-abundance h-BN: Caldwell et al., Nat. Commun. 5, 5221 (2014), Table S1
           (arXiv:1404.0494). The table prints the two axis labels interchanged; the assignment here
           follows its text (in-plane phonon in the upper band).
    moo3   biaxial alpha-MoO3, x = [100], y = [001], z = [010]: Alvarez-Perez et al., Adv. Mater. 32,
           1908176 (2020), Table 1 (arXiv:1912.06267)
    sio2   fused silica, 300-1400 cm^-1: 11 Lorentz poles fitted to Franta et al., Proc. SPIE 9890,
           989014 (2016). The Lorentz tails overstate the small loss between the bands.
    si     undoped silicon, 11.7 at all frequencies
"""

from __future__ import annotations

import numpy as np

from .core import Z0, Sheet

SIGMA0 = 6.085337e-5  # e^2 / (4 hbar), S
EV = 8065.544  # cm^-1 per eV
KB = 8.617333e-5  # eV/K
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
_moo3 = (phonon(5.78, (506.7, 534.3, 49.1), (821.4, 963.0, 6.0), (998.7, 999.2, 0.35)),
         phonon(6.07, (544.6, 850.1, 9.5)),
         phonon(4.47, (956.7, 1006.9, 1.5)))
_SIO2 = ((0.62773, 442.74, 80.0), (0.44428, 457.54, 23.78), (0.01891, 523.0, 80.0), (0.03849, 782.0, 52.43),
         (0.02179, 812.25, 17.81), (0.05954, 1041.59, 12.98), (0.0881, 1055.7, 13.01), (0.108, 1068.51, 13.94),
         (0.12646, 1081.95, 15.95), (0.14328, 1097.23, 21.31), (0.02684, 1182.27, 39.07))
si = 11.7


def hbn(nu):
    return tuple(f(nu) for f in _hbn)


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


def drude_sheet(n, m, gamma, twist=0.0):
    """2D electron gas: density n (cm^-2), effective mass m (electron masses), scattering rate
    gamma (cm^-1). Pass m = (mx, my) for an anisotropic one such as black phosphorus."""
    mx, my = m if isinstance(m, tuple) else (m, m)

    def sigma(nu, q):
        s = 1j * n * 1.4959987e-15 / (nu + 1j * gamma)  # e^2 / (2 pi c m_e), per cm^2 and cm^-1
        return s / mx, s / my
    return Sheet(sigma, twist)


def graphene(EF, gamma=20.0, T=300.0, local=True, B=0.0):
    """Graphene with Fermi energy EF (eV), scattering rate gamma (cm^-1) and temperature T (K).

    gamma = 5309 / tau[fs]. local=True is the q = 0 conductivity (intraband + interband). local=False
    keeps the q dependence (random-phase approximation with Mermin's number-conserving damping),
    needed once q approaches omega/v_F; its thermal average is good to about 1 %. v_F = 1e6 m/s.

    B is a magnetic field normal to the sheet (tesla, positive into the stack). It gives the q = 0
    conductivity of the Landau levels, all with the same width gamma, including the Hall part.
    EF is then the chemical potential. r_p does not depend on the sign of B; r_ps and r_sp do.
    """
    if gamma <= 0 or T < 0:
        raise ValueError("graphene needs gamma > 0 and T >= 0")
    if B and not local:
        raise ValueError("the magnetic-field conductivity is local; use local=True with B")
    kT = KB * T
    if B:
        return Sheet(lambda nu, q: _landau_conductivity(nu, EF, gamma, kT, B))

    # Finite T averages the T = 0 result over Fermi energies with weight -df/dE
    # (P. F. Maldague, Surf. Sci. 73, 296 (1978)).
    def local_sigma(nu, q):
        z = (nu + 1j * gamma) / EV
        if T == 0:
            weight, inter = abs(EF), np.log((2 * abs(EF) - z) / (2 * abs(EF) + z))
        else:
            weight = 2 * kT * np.logaddexp(EF / (2 * kT), -EF / (2 * kT))
            # The log is singular at 2 mu = hbar omega, so it is integrated exactly over narrow boxes.
            x = np.linspace(-25, 25, 251)
            share = np.diff(1 / (1 + np.exp(-x))) / np.diff(kT * x)
            steps = [_log_integral(z, mu) for mu in EF + kT * x]
            inter = sum(p * (hi - lo) for p, lo, hi in zip(share, steps, steps[1:]))
        return SIGMA0 / np.pi * (4j * weight / z + 1j * inter)

    u, w = np.polynomial.legendre.leggauss(48) if T > 0 else (np.zeros(1), np.full(1, 2.0))
    levels = list(zip(np.abs(EF + 2 * kT * np.arctanh(u)), w / 2))

    def nonlocal_sigma(nu, q):
        z = (nu + 1j * gamma) / EV
        # Below this q the result equals the local one to 1e-6 and round-off would take over.
        hvq = np.maximum(np.abs(q) * HBAR_VF, 1e-3 * np.abs(z))
        chi = sum(p * _dirac_response(z, hvq, mu) for mu, p in levels)
        static = sum(p * _dirac_response(0j, hvq, mu).real for mu, p in levels)
        g = 1j * gamma / nu
        chi = (1 + g) * chi / (1 + g * chi / static)
        return SIGMA0 * 4j * nu / EV * chi / hvq**2

    return Sheet(local_sigma if local else nonlocal_sigma)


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

    def occupation(E):
        return np.heaviside(EF - E, 0.5) if kT == 0 else 0.5 - 0.5 * np.tanh((E - EF) / (2 * kT))

    xx, xy = 0, 0
    for lower, upper in ((M[:-1], M[1:]), (-M[:-1], M[1:]), (M[:-1], -M[1:]), (-M[:-1], -M[1:])):
        F, D = occupation(lower) - occupation(upper), upper - lower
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
    """T = 0 density response of graphene times (hbar v_F)^2 (eV), at complex energy z (Im z > 0;
    for z = 0 take the real part).

    Closed form on the imaginary axis (Barlas et al., PRL 98, 236601 (2007)) continued to the upper half plane.
    """
    f = lambda x: np.arcsin(x) + x * np.sqrt(1 - x**2)
    x1, x2 = (2 * mu + z) / hvq + 0j, (2 * mu - z) / hvq + 0j
    return -2 * mu / np.pi - hvq**2 / (4 * np.sqrt(hvq**2 - z**2 + 0j)) * (1 - (f(x1) + f(x2)) / np.pi)
