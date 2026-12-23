"""Redraw the README graphics: python assets/make_assets.py

Everything in the figure is computed with rpstack. Needs matplotlib and the open-licensed Mukta Mahee
font (ships with macOS); the logo text is converted to outlines.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath

from rpstack import Layer, Stack, graphene, hbn, moo3, si, sio2

HERE = Path(__file__).resolve().parent
PLUM, ORANGE, PINK, GOLD, CREAM = "#2a1b4d", "#f0603f", "#b5367a", "#fbb040", "#fff6ea"
THEMES = {"light": ("#ffffff", PLUM, "#77738a"), "dark": ("#0d1117", "#e6e3f0", "#8b8aa0")}  # page, text, muted


def logo(theme):
    """Round badge (light reflecting off a stack) and a two-tone wordmark, as an SVG."""
    dark = theme == "dark"
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_aspect("equal")
    badge = Circle((0, 20), 34, fc="#3a2a66" if dark else PLUM, ec="none")
    ax.add_patch(badge)
    for y, height, color in ((6, 8, GOLD), (-3, 8, ORANGE), (-14, 10, PINK)):
        layer = Rectangle((-40, y), 80, height, fc=color, ec="none")
        ax.add_patch(layer)
        layer.set_clip_path(badge)
    ax.plot([-19, 0, 17], [42.6, 16, 39.8], color=CREAM, lw=3.2, solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(Polygon([[20, 44], [11.6, 40.3], [19.4, 34.8]], fc=CREAM, ec=CREAM, lw=1.2, joinstyle="round"))
    font = fm.FontProperties(family="MuktaMahee SemiBold")
    first = TextPath((48, 0), "rp", size=56, prop=font)
    second = TextPath((first.get_extents().x1 + 2.5, 0), "stack", size=56, prop=font)
    ax.add_patch(PathPatch(first, fc=ORANGE, ec="none"))
    ax.add_patch(PathPatch(second, fc="#ece9f5" if dark else PLUM, ec="none"))
    x1 = second.get_extents().x1
    ax.set_xlim(-40, x1 + 6)
    ax.set_ylim(-24, 64)
    fig.set_size_inches((x1 + 46) / 60, 88 / 60)
    fig.savefig(HERE / f"logo-{theme}.svg", transparent=True, metadata={"Date": None})
    plt.close(fig)


def panels():
    """(title, x, y, Im r_p, color limit, x label, y label, x ticks, y ticks) for each map."""
    nu, q = np.linspace(700, 1700, 700), np.linspace(1e-3, 0.12, 500)
    yield ("graphene on hBN", q * 1e3, nu, Stack([graphene(EF=0.4), Layer(hbn, 30)], sio2).rp(nu[:, None], q).imag, 3,
           "q (µm$^{-1}$)", "wavenumber (cm$^{-1}$)", (50, 100), (800, 1200, 1600))
    k = np.linspace(-0.04, 0.04, 501)
    q, phi = np.hypot(k, k[:, None]), np.degrees(np.arctan2(k[:, None], k))
    for title, layers, label in (("MoO$_3$ film", [Layer(moo3, 150)], "q$_y$ (µm$^{-1}$)"),
                                 ("two films, 65° twist", [Layer(moo3, 100), Layer(moo3, 100, twist=65)], "")):
        yield (title, k * 1e3, k * 1e3, Stack(layers, sio2).rp(910, q, phi).imag, 2.5, "q$_x$ (µm$^{-1}$)", label,
               (-30, 0, 30), (-30, 0, 30))
    nu, fields = np.linspace(600, 1800, 700), np.linspace(0.5, 15, 400)
    fan = [Stack([graphene(EF=0, gamma=15, T=100, B=B), Layer(hbn, 30)], si).rp(nu, 0.03).imag for B in fields]
    yield ("graphene on hBN vs. field", fields, nu, np.array(fan).T, 2, "field (T)", "", (5, 10, 15), (800, 1200, 1600))


def figure(theme, data):
    page, text, muted = THEMES[theme]
    plt.rcParams.update({"font.family": ["MuktaMahee Regular", "DejaVu Sans"], "font.size": 15, "mathtext.default": "regular",
                         "text.color": text, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.75), facecolor=page)
    fig.subplots_adjust(left=0.066, right=0.925, bottom=0.19, top=0.88, wspace=0.3)
    for ax, (title, x, y, values, top, xlabel, ylabel, xticks, yticks) in zip(axes, data):
        ax.set_facecolor(page)
        image = ax.imshow(np.clip(values / top, 0, 1), extent=(x[0], x[-1], y[0], y[-1]), origin="lower", cmap="magma",
                          vmin=0, vmax=1, aspect="auto", interpolation="bilinear")
        frame = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.05", transform=ax.transAxes, fc="none", ec="none")
        ax.add_patch(frame)
        image.set_clip_path(frame)
        ax.set_box_aspect(1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=13)
        ax.set(xticks=xticks, yticks=yticks)
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14, labelpad=-1)
        ax.set_title(title, fontsize=16, loc="left", pad=9)
    bar = fig.colorbar(image, cax=fig.add_axes([0.943, 0.28, 0.009, 0.5]), ticks=[0, 1])
    bar.outline.set_visible(False)
    bar.ax.set_yticklabels(["0", "max"], fontsize=13)
    bar.ax.tick_params(length=0)
    bar.ax.set_title("Im r$_p$", fontsize=14, pad=9)
    fig.savefig(HERE / f"hero-{theme}.png", dpi=150, facecolor=page)
    plt.close(fig)


if __name__ == "__main__":
    data = list(panels())
    for name in THEMES:
        logo(name)
        figure(name, data)
