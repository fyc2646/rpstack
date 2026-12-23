"""Polariton modes: the poles of r_p at complex in-plane momentum and real frequency.

Poles are located by contour integrals of r_p around overlapping ellipses along the real q axis, which finds every
pole inside (L. M. Delves and J. N. Lyness, Math. Comput. 21, 543 (1967)), then refined by Newton iteration on
1/r_p. Poles at neighboring frequencies are joined by following each one in small frequency steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import _principal

MIN_STRENGTH = 1e-4  # |residue| / |q| below which a pole leaves no trace in r_p
MOMENTS = 6  # most poles one ellipse can hold


@dataclass(frozen=True)
class Mode:
    """One polariton branch: wavenumbers `nu` (cm^-1) and complex momenta `q` (1/nm)."""

    nu: np.ndarray
    q: np.ndarray

    @property
    def wavelength(self):
        """Polariton wavelength 2 pi / Re q, in nm."""
        return 2 * np.pi / self.q.real

    @property
    def propagation_length(self):
        """Distance over which the field amplitude falls to 1/e, 1 / |Im q|, in nm."""
        return 1 / np.abs(self.q.imag)

    @property
    def quality(self):
        """Re q / |Im q|."""
        return self.q.real / np.abs(self.q.imag)

    @property
    def group_velocity(self):
        """d omega / d Re q in units of c, from differences between grid points. Negative for
        backward waves, whose Im q is negative too. Needs at least two frequencies."""
        return np.gradient(2 * np.pi * self.nu * 1e-7, self.q.real) if len(self.nu) > 1 else np.array([np.nan])


def find_modes(stack, nu, q, phi=0.0, max_loss=0.35):
    """Polariton branches of a stack, as a list of Mode, the longest first.

    nu: one wavenumber or an increasing array (cm^-1). q: search range (qmin, qmax) in 1/nm.
    phi: direction of the momentum in degrees. max_loss: largest |Im q| / Re q to search; a small value skips
    strongly damped modes and is faster.

    Below the light line of the substrate, poles are leaky modes.
    Modes buried too deep to show in r_p (residue below 1e-4 |q|) are left out.
    """
    nu = np.atleast_1d(np.asarray(nu, float))
    qmin, qmax = q
    if not 0 < qmin < qmax:
        raise ValueError("the search range needs 0 < qmin < qmax")
    if np.any(np.diff(nu) <= 0):
        raise ValueError("wavenumbers must increase")
    inverse = lambda n, k: stack._inverse_rp(n, k, phi)

    row, left, right = _intervals(stack, nu, qmin, qmax)
    found_row, found_q = np.empty(0, int), np.empty(0, complex)
    for _ in range(6):
        box, guess = _poles_inside(stack, nu[row], left, right, phi, max_loss)
        seed_row, guess = _distinct(row[box], guess, 1e-3)  # neighboring ellipses overlap
        root, strength = _refine(inverse, nu[seed_row], guess, limits=(qmin / 2, 2 * qmax))
        keep = ((root.real >= qmin) & (root.real <= qmax) & (np.abs(root.imag) < max_loss * root.real)
                & (strength > MIN_STRENGTH))
        found_row = np.concatenate([found_row, seed_row[keep]])
        found_q = np.concatenate([found_q, root[keep]])
        found_row, found_q = _distinct(found_row, found_q)
        # An ellipse that is nearly full may hide more poles: halve it and look again.
        inside = np.array([np.sum((found_row == r) & (found_q.real > a) & (found_q.real < b))
                           for r, a, b in zip(row, left, right)])
        full = inside >= MOMENTS - 1
        if not full.any():
            break
        middle = (left[full] + right[full]) / 2
        row = np.tile(row[full], 2)
        left, right = np.concatenate([left[full], middle]), np.concatenate([middle, right[full]])
    return _join(inverse, nu, found_row, found_q)


def _intervals(stack, nu, qmin, qmax):
    """Overlapping q intervals for every frequency, none straddling a light line (a branch point of r_p)."""
    k0 = 2 * np.pi * nu * 1e-7
    media = [*_principal(stack.superstrate, nu)[:1], *_principal(stack.substrate.eps, nu)]
    lines = np.array([np.broadcast_to(np.sqrt(e).real * k0, nu.shape) for e in media])
    out = []
    for i in range(len(nu)):
        inner = np.unique(lines[:, i][(lines[:, i] > qmin) & (lines[:, i] < qmax)])
        ends = np.array([qmin, *inner, qmax])
        for a, b in zip(ends, ends[1:]):
            n = int(np.ceil(np.log(b / a) / np.log(1.25)))
            edges = np.geomspace(a, b, 2 * n + 1)
            out += [(i, edges[j], edges[j + 2]) for j in range(2 * n - 1)]
    row, left, right = zip(*out)
    return np.array(row), np.array(left), np.array(right)


def _poles_inside(stack, nu, left, right, phi, max_loss, points=64):
    """Estimates of the poles of r_p in each ellipse, at most MOMENTS: (ellipse index, momentum)."""
    theta = 2 * np.pi * (np.arange(points) + 0.5) / points
    center, a = (left + right) / 2, (right - left) / 2
    b = np.maximum(max_loss * center, a)
    u = (a[:, None] * np.cos(theta) + 1j * b[:, None] * np.sin(theta)) / b[:, None]
    du = (-a[:, None] * np.sin(theta) + 1j * b[:, None] * np.cos(theta)) / b[:, None]
    r = stack.rp(nu[:, None], center[:, None] + b[:, None] * u, phi)
    moments = np.stack([(r * u**k * du).mean(1) / 1j for k in range(2 * MOMENTS)], axis=1)
    index = np.arange(MOMENTS)[:, None] + np.arange(MOMENTS)
    H0, H1 = moments[:, index], moments[:, index + 1]
    estimates = np.linalg.eigvals(np.linalg.pinv(H0, rcond=1e-9) @ H1)
    # Directions outside the rank of H0 come out as zeros. Estimates well outside belong to other ellipses.
    x, y = estimates.real * (b / a)[:, None], estimates.imag
    # Residues that reproduce the moments tell poles from numerical noise.
    powers = estimates[:, None] ** np.arange(2 * MOMENTS)[:, None]
    residues = (np.linalg.pinv(powers, rcond=1e-9) @ moments[:, :, None])[:, :, 0]
    visible = np.abs(residues) * b[:, None] > 0.1 * MIN_STRENGTH * center[:, None]
    box, column = np.nonzero(visible & (np.abs(estimates) > 1e-12) & (np.hypot(x, y) < 1.3))
    return box, center[box] + b[box] * estimates[box, column]


def _refine(f, nu, q, steps=20, limits=(0, np.inf)):
    """Newton iteration to a zero of f(nu, q). Returns nan where it does not converge or Re q leaves the limits,
    and |1/f'| / |q|."""
    q, strength, active = q.astype(complex), np.full(len(q), np.nan), np.flatnonzero(np.isfinite(q))
    done = np.zeros(len(q), bool)
    with np.errstate(all="ignore"):
        for _ in range(steps):
            if not len(active):
                break
            n, x = nu[active], q[active]
            h = 1e-6 * np.abs(x)
            value = f(n, x)
            slope = (f(n, x + h) - value) / h
            step = value / slope
            size = np.abs(step / x)
            x = x - step * np.minimum(1, 0.1 / np.maximum(size, 1e-300))
            q[active], strength[active], done[active] = x, 1 / np.abs(slope * x), size < 1e-10
            inside = (x.real > limits[0]) & (x.real < limits[1]) & (np.abs(x.imag) < x.real)
            active = active[np.isfinite(x) & inside & (size >= 1e-10)]
    return np.where(done, q, np.nan), strength


def _distinct(row, q, tolerance=1e-6):
    """Drop repeated roots at the same frequency."""
    order = np.lexsort((q.imag, q.real, row))
    row, q = row[order], q[order]
    keep = []
    for i in range(len(q)):
        same = [j for j in keep[-8:] if row[j] == row[i] and abs(q[j] - q[i]) < tolerance * abs(q[i])]
        if not same:
            keep.append(i)
    return row[keep], q[keep]


def _join(f, nu, row, q):
    """Chain the roots at successive frequencies into branches."""
    follower = np.full(len(q), -1)
    pending = np.flatnonzero(row < len(nu) - 1)
    previous = np.full(len(q), np.nan, complex)
    for steps in (2, 4, 8, 16, 32, 64):
        if not len(pending):
            break
        start, stop = nu[row[pending]], nu[row[pending] + 1]
        now, before = q[pending], q[pending]
        for k in range(1, steps + 1):  # predict linearly, correct by Newton
            ahead = _refine(f, start + (stop - start) * k / steps, 2 * now - before, 8)[0]
            now, before = ahead, now
        settled = np.abs(now - previous[pending]) < 1e-6 * np.abs(now)  # same end point with half the steps
        for i, end in zip(pending[settled], now[settled]):
            target = np.flatnonzero(row == row[i] + 1)
            if len(target):
                j = target[np.argmin(np.abs(q[target] - end))]
                if abs(q[j] - end) < 1e-6 * abs(end):
                    follower[i] = j
        previous[pending] = now
        pending = pending[~settled]
    modes, starts = [], np.setdiff1d(np.arange(len(q)), follower)
    for i in starts:
        chain = [i]
        while follower[chain[-1]] >= 0:
            chain.append(follower[chain[-1]])
        modes.append(Mode(nu[row[chain]], q[chain]))
    return sorted(modes, key=lambda m: (-len(m.nu), m.q[0].real))
