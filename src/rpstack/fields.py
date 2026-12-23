"""Real-space waves launched by a point dipole above a stack."""

from __future__ import annotations

import warnings

import numpy as np

from .core import Layer, _principal, _root
from .modes import find_modes

CUTOFF = 18.0  # the spectrum is cut where the evanescent factor is exp(-18)
MOST_POINTS = 3e7


def dipole_field(stack, nu, size, height, z=0.0, n=401):
    """Field E_z reflected by the stack when a vertical dipole sits `height` nm above it.

    Returns x and the complex field on the square (x, x), indexed [y, x], in the plane z nm above the surface.
    The unit is p / (4 pi eps0 eps_top nm^3) for a dipole moment p; the dipole's own direct field is not included.
    nu: one wavenumber (cm^-1). size: width of the square (nm). n: points along each side.
    height + z sets the finest detail, as the tip radius does in a near-field microscope.

    E_z = (1 / 2 pi) int d^2q (i q^2 / kz) r_p(q) exp(i q.r + i kz (height + z)), summed on a grid of momenta
    fine enough that the waves die out before they reach the neighboring copies of the periodic sum. The error is
    about 1e-5 of the largest field.
    """
    rise = height + z
    if not (height > 0 and z >= 0):
        raise ValueError("the dipole must be above the surface (height > 0) and the plane not below it (z >= 0)")
    if n < 2:
        raise ValueError("the map needs at least 2 points along each side")
    k0 = 2 * np.pi * nu * 1e-7
    x = np.linspace(-size / 2, size / 2, n)
    dx = x[1] - x[0]
    eps = _principal(stack.superstrate, np.asarray(float(nu)))[0]
    qmax = CUTOFF / rise + k0 * np.sqrt(eps).real

    decay = _slowest_decay(stack, nu, qmax)
    width = size + 10 / decay if decay else 2 * size
    width = max(width, 2 * size, 20 * rise)
    N = int(np.ceil(width / dx))
    dq = 2 * np.pi / (N * dx)
    m = int(qmax / dq)
    if 1.6 * m**2 > MOST_POINTS:
        raise ValueError(f"this map needs {1.6 * m**2:.1g} momenta. Increase height or make the map smaller; "
                         f"the longest propagation length is {1 / decay if decay else 0:.0f} nm")

    # 1 / kz is singular at the light line, where a grid would sample it poorly. With r_p replaced by a constant the
    # integral is the field of an image dipole, so the value of r_p at the light line is split off and done exactly.
    k, fine = k0 * np.sqrt(eps), dq / 12
    shine = stack.rp(nu, k.real + np.array([[-0.1], [0.1]]) * fine, np.arange(0, 180, 10.0)).mean()

    def spectrum(qx, qy):
        q = np.hypot(qx, qy)
        kz = _root(k**2 - q**2)
        r = stack.rp(nu, q, np.degrees(np.arctan2(qy, qx))) - shine
        # r_p varies on the scale of k0 near the light lines. A smooth window hands that region to a finer grid.
        window = 1 / (1 + np.exp(np.minimum((q - patch) / (1.5 * dq), 700)))
        return 1j * q**2 / kz * np.exp(1j * kz * rise) * r, window

    below = max(np.sqrt(e).real for e in _principal(stack.substrate.eps, np.asarray(float(nu))))
    patch = k0 * max(np.sqrt(eps).real, min(below, 5)) + 21 * dq

    # r_p(-q) = r_p(q), so half of the momentum plane is enough. Momenta beyond the resolution of the output grid
    # fold back onto it, which leaves the values at the grid points exact.
    i = np.arange(-m, m + 1)
    grid = np.zeros(N * N, complex)
    for rows in np.array_split(np.arange(m + 1), max(1, m * m // 200_000)):
        ix, iy = (a.ravel() for a in np.meshgrid(i, rows))
        keep = (ix**2 + iy**2 <= m**2) & ((iy > 0) | (ix > 0))
        ix, iy = ix[keep], iy[keep]
        s, window = spectrum(dq * ix, dq * iy)
        for sign in (1, -1):
            values = s * (1 - window) * np.exp(1j * sign * dq * (ix + iy) * x[0])
            index = (sign * iy % N) * N + sign * ix % N
            grid += np.bincount(index, values.real, N * N) + 1j * np.bincount(index, values.imag, N * N)
    field = np.fft.ifft2(grid.reshape(N, N))[:n, :n] * N**2 * dq**2 / (2 * np.pi)

    half = (np.arange(int(np.ceil((patch + 24 * dq) / fine))) + 0.5) * fine
    qx, qy = np.concatenate([-half[::-1], half]), half
    s, window = spectrum(qx, qy[:, None])
    wave = np.exp(1j * x[:, None] * qy) @ (s * window) @ np.exp(1j * qx[:, None] * x)
    field = field + (wave + wave[::-1, ::-1]) * fine**2 / (2 * np.pi)

    R = np.sqrt(x**2 + x[:, None] ** 2 + rise**2)
    cos2 = (rise / R) ** 2
    image = np.exp(1j * k * R) * (k**2 * (1 - cos2) / R + (3 * cos2 - 1) * (1 / R**3 - 1j * k / R**2))
    return x, field + shine * image


def _slowest_decay(stack, nu, qmax):
    """Smallest |Im q| among the modes in all directions, or None without modes."""
    lines = [np.sqrt(e).real * 2 * np.pi * nu * 1e-7 for e in _principal(stack.superstrate, np.asarray(float(nu)))[:1]]
    isotropic = all(not _anisotropic(s, nu) for s in (*stack.layers, stack.substrate))
    decays = [abs(m.q[0].imag) for phi in ([0.0] if isotropic else np.arange(0, 180, 10.0))
              for m in find_modes(stack, nu, (1.01 * lines[0], qmax), phi)]
    if not decays:
        return None
    if min(decays) < 1e-6 * qmax:
        warnings.warn("a mode is nearly lossless; the map is only right close to the dipole")
    return max(min(decays), 1e-6 * qmax)


def _anisotropic(s, nu):
    """Whether a layer or sheet responds differently along the in-plane axes."""
    if isinstance(s, Layer):
        ex, ey, _ = _principal(s.eps, np.asarray(float(nu)))
    else:
        value = s.sigma(np.asarray(float(nu)), 0.01) if callable(s.sigma) else s.sigma
        ex, ey = value[:2] if isinstance(value, tuple) else (value, value)
    return not np.allclose(ex, ey, rtol=1e-12, atol=0)
