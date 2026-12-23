"""Maps of Im r_p and of launched waves. Need matplotlib: pip install rpstack[plot]."""

import numpy as np

from .fields import dipole_field


def plot_dispersion(stack, nu, q, phi=0.0, ax=None, **kwargs):
    """Im r_p against q (horizontal, um^-1) and nu (vertical, cm^-1). nu and q are 1D arrays."""
    nu, q = np.asarray(nu, float), np.asarray(q, float)
    ax = _map(ax, q * 1e3, nu, stack.rp(nu[:, None], q, phi).imag, kwargs)
    ax.set(xlabel="q (µm$^{-1}$)", ylabel="Wavenumber (cm$^{-1}$)")
    return ax


def plot_isofrequency(stack, nu, qmax, n=401, ax=None, **kwargs):
    """Im r_p against (qx, qy) up to qmax (1/nm) at one wavenumber nu (cm^-1)."""
    x = np.linspace(-qmax, qmax, n)
    values = stack.rp(nu, np.hypot(x, x[:, None]), np.degrees(np.arctan2(x[:, None], x))).imag
    ax = _map(ax, x * 1e3, x * 1e3, values, kwargs)
    ax.set(xlabel="$q_x$ (µm$^{-1}$)", ylabel="$q_y$ (µm$^{-1}$)", aspect="equal")
    return ax


def plot_field(stack, nu, size, height, z=0.0, n=401, ax=None, **kwargs):
    """Re E_z of the waves launched by a dipole; see dipole_field. The color scale is arbitrary."""
    x, field = dipole_field(stack, nu, size, height, z, n)
    top = np.percentile(np.abs(field.real), 97)
    ax = _map(ax, x * 1e-3, x * 1e-3, field.real / top, {"cmap": "RdBu_r", "vmin": -1, "vmax": 1} | kwargs, "Re $E_z$ (arb.)")
    ax.set(xlabel="x (µm)", ylabel="y (µm)", aspect="equal")
    return ax


def _map(ax, x, y, values, kwargs, label="Im $r_p$"):
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.subplots(layout="constrained")[1]
    style = {"cmap": "magma", "vmin": 0, "vmax": np.nanpercentile(values, 98), "shading": "nearest",
             "rasterized": True} | kwargs
    ax.figure.colorbar(ax.pcolormesh(x, y, values, **style), ax=ax, label=label)
    return ax
