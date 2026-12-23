"""Maps of Im r_p. Need matplotlib: pip install rpstack[plot]."""

import numpy as np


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


def _map(ax, x, y, values, kwargs):
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.subplots(layout="constrained")[1]
    style = {"cmap": "magma", "vmin": 0, "vmax": np.nanpercentile(values, 98), "shading": "nearest",
             "rasterized": True} | kwargs
    ax.figure.colorbar(ax.pcolormesh(x, y, values, **style), ax=ax, label="Im $r_p$")
    return ax
