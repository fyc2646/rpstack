"""Reflection from a planar stack, by recursion of the 2x2 surface admittance.

In the frame of the in-plane momentum q (axis 1 along q, axis 2 across it), with kappa = q/k0,
lengths in 1/k0 and H scaled by the vacuum impedance, Maxwell's equations in a layer are

    dE/dz = i P J,   dJ/dz = i Q E,   E = (E1, E2),  J = (H2, -H1),
    P = diag(1 - kappa^2/eps_z, 1),   Q = eps_inplane - diag(0, kappa^2).

The waves are exp(+-i K z) with K = sqrt(P Q) and every eigenvalue taken with Im >= 0. The
admittance Y, J = Y E, is carried from the substrate to the top surface. Only decaying
exponentials appear, so large q and thick layers do not overflow. A conductive sheet adds
Z0*sigma to Y.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

Z0 = 376.730313668  # vacuum impedance, ohm


@dataclass(frozen=True)
class Layer:
    """A layer of thickness `d` (nm).

    eps: number, array matching nu, or callable eps(nu). Return a single value for an isotropic
    medium, a tuple (in-plane, out-of-plane) for a uniaxial one, or (x, y, z) for a biaxial one.
    One principal axis must be normal to the layer.
    twist: angle in degrees of the crystal x axis from the lab x axis.
    """

    eps: Any
    d: float
    twist: float = 0.0

    def __post_init__(self):
        if not self.d >= 0:
            raise ValueError(f"layer thickness must be >= 0 nm, got {self.d}")


@dataclass(frozen=True)
class Sheet:
    """A 2D material of zero thickness.

    sigma: sheet conductivity in siemens: number, array matching nu, or callable sigma(nu, q).
    Return a single value, a tuple (xx, yy) for an in-plane anisotropic sheet, or (xx, yy, xy) for
    one with a Hall conductivity, where sigma_yx = -sigma_xy.
    twist: angle in degrees of the crystal x axis from the lab x axis.
    """

    sigma: Any
    twist: float = 0.0


class Stack:
    """Layers and sheets, listed from the top (incidence side) down, on a semi-infinite substrate.

        Stack([graphene(EF=0.4), Layer(hbn, 30)], substrate=sio2).rp(nu, q)

    substrate: a permittivity as in Layer, or Layer(eps, np.inf, twist) to rotate it.
    superstrate: isotropic permittivity of the incidence medium.
    """

    def __init__(self, layers: Sequence[Layer | Sheet], substrate, superstrate=1.0):
        self.layers = tuple(layers)
        self.substrate = substrate if isinstance(substrate, Layer) else Layer(substrate, np.inf)
        self.superstrate = superstrate
        for s in self.layers:
            if not isinstance(s, (Layer, Sheet)):
                raise TypeError(f"expected Layer or Sheet, got {s!r}; write Layer(eps, d) for a film")
            if isinstance(s, Layer) and not np.isfinite(s.d):
                raise ValueError("only the substrate can be infinitely thick")

    def rp(self, nu, q, phi=0.0):
        """p-polarized reflection coefficient r_pp at wavenumber nu (cm^-1), in-plane momentum q
        (1/nm) and direction phi (degrees from the lab x axis).

        Arguments broadcast: rp(nu[:, None], q) is a dispersion map. The sign is that of the
        magnetic field: r_p -> +1 for a perfect conductor, and Im r_p > 0 at polaritons.
        """
        return -self._reflect(nu, q, phi)[0][0, 0][()]

    def coefficients(self, nu, q, phi=0.0):
        """(r_pp, r_ps, r_sp, r_ss); r_ps is p-polarized output for s-polarized input.

        Cross terms are ratios of electric-field amplitudes. They vanish unless the stack is
        anisotropic in the plane with its axes off q, or a sheet has a Hall conductivity. Their sign
        refers to right-handed axes (x, y, z) with z pointing into the stack.
        """
        R, c = self._reflect(nu, q, phi)  # c = kz / k is the cosine of the incidence angle
        return -R[0, 0][()], (-R[0, 1] / c)[()], (R[1, 0] * c)[()], R[1, 1][()]

    def _reflect(self, nu, q, phi):
        """Reflection matrix of the tangential electric field, and cos(incidence angle)."""
        nu, q, phi = (np.asarray(v, float) for v in (nu, q, phi))
        if np.any(nu <= 0):
            raise ValueError("wavenumbers must be positive")
        # Matrices carry two leading axes, so every one needs the full number of grid axes.
        ndim = np.broadcast(nu, q, phi).ndim
        phi = phi.reshape((1,) * (ndim - phi.ndim) + phi.shape)
        k0 = 2 * np.pi * nu * 1e-7  # 1/nm
        kappa2 = (q / k0) ** 2
        kappa2 = kappa2.reshape((1,) * (ndim - kappa2.ndim) + kappa2.shape)
        Y = _modes(self.substrate, nu, kappa2, phi)[0]
        for s in reversed(self.layers):
            if isinstance(s, Sheet):
                sigma = s.sigma(nu, q) if callable(s.sigma) else s.sigma
                xx, yy, *hall = sigma if isinstance(sigma, tuple) else (sigma, sigma)
                Y = Y + Z0 * _rotated(_passive(xx, "Re(sigma)", 1), _passive(yy, "Re(sigma)", 1), phi - s.twist, *hall)
            else:
                Yj, K, k1, k2 = _modes(s, nu, kappa2, phi)
                X = _propagator(K, k1, k2, k0 * s.d)
                G = _mul(X, _mul(_mul(_inv(Yj + Y), Yj - Y), X))
                Y = _mul(Yj, _mul(_eye(G) - G, _inv(_eye(G) + G)))
        top = _principal(self.superstrate, nu)
        if not (top[0] is top[1] is top[2]):
            raise ValueError("the superstrate must be isotropic")
        kz = _root(top[0] - kappa2)
        Y0 = _mat(top[0] / kz, 0, 0, kz)
        return _mul(_inv(Y0 + Y), Y0 - Y), kz / np.sqrt(top[0])


# ---------------------------------------------------------------- material tensors
def _passive(value, name, part=1j):
    """Complex array of a material value; warns when it has gain, usually a sign-convention slip."""
    v = np.asarray(value, complex)
    loss = v.real if part == 1 else v.imag
    if np.any(loss < -1e-9 * np.abs(v)):
        warnings.warn(f"{name} < 0 (gain). Materials must follow exp(-i omega t).")
    return v


def _principal(eps, nu):
    """(eps_x, eps_y, eps_z) on the wavenumber grid."""
    e = eps(nu) if callable(eps) else eps
    e = e if isinstance(e, tuple) else (e,)
    if len(e) > 3:
        raise ValueError("a permittivity has one, two (in-plane, out-of-plane) or three (x, y, z) values")
    e = [_passive(v(nu) if callable(v) else v, "Im(eps)") for v in e]
    # A trace of loss picks the outgoing wave in lossless media and keeps the light line finite.
    e = [v + 1e-14j * np.abs(v) for v in e]
    return (e[0], e[0], e[0]) if len(e) == 1 else (e[0], e[0], e[1]) if len(e) == 2 else tuple(e)


def _rotated(xx, yy, angle_deg, xy=0.0):
    """In-plane tensor [[xx, xy], [-xy, yy]] in the frame of q, at angle_deg from the crystal x axis."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    off = (yy - xx) * s * c
    return _mat(xx * c**2 + yy * s**2, off + xy, off - xy, xx * s**2 + yy * c**2)


def _modes(layer, nu, kappa2, phi):
    """Admittance Y, wave matrix K and its eigenvalues k1, k2 (Im k1 >= Im k2 >= 0)."""
    ex, ey, ez = _principal(layer.eps, nu)
    (a, b), (_, c) = _rotated(ex, ey, phi - layer.twist)
    p = 1 - kappa2 / ez
    M = _mat(p * a, p * b, b, c - kappa2)
    mean, half = (M[0, 0] + M[1, 1]) / 2, (M[0, 0] - M[1, 1]) / 2
    split = np.sqrt(half**2 + M[0, 1] * M[1, 0])
    k1, k2 = _root(mean + split), _root(mean - split)
    swap = k1.imag < k2.imag
    k1, k2 = np.where(swap, k2, k1), np.where(swap, k1, k2)
    K = (M + k1 * k2 * _eye(M)) / (k1 + k2)  # square root of a 2x2 matrix
    return np.stack([K[0] / p, K[1]]), K, k1, k2


def _propagator(K, k1, k2, d):
    """exp(i K d). Written with expm1 so that equal eigenvalues need no special case."""
    w = 1j * (k1 - k2) * d
    small = np.abs(w) < 1e-12
    ratio = np.where(small, 1, np.expm1(w) / np.where(small, 1, w))
    return np.exp(1j * k2 * d) * (_eye(K) + 1j * d * ratio * (K - k2 * _eye(K)))


# ---------------------------------------------------------------- 2x2 matrices, shape (2, 2, ...)
def _root(z):
    k = np.sqrt(z)
    return np.where(k.imag < 0, -k, k)


def _mat(a, b, c, d):
    m = np.stack(np.broadcast_arrays(a, b, c, d)).astype(complex)
    return m.reshape(2, 2, *m.shape[1:])


def _eye(like):
    return np.eye(2).reshape(2, 2, *(1,) * (like.ndim - 2))


def _mul(A, B):
    return np.stack([np.stack([A[i, 0] * B[0, j] + A[i, 1] * B[1, j] for j in (0, 1)]) for i in (0, 1)])


def _inv(A):
    (a, b), (c, d) = A
    return _mat(d, -b, -c, a) / (a * d - b * c)
