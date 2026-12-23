"""Dipole field maps, against closed forms and direct integration."""

import numpy as np
import pytest
from scipy.special import j0

from rpstack import Layer, Sheet, Stack, dipole_field, find_modes, graphene, hbn, moo3, plot_field, sio2


def test_image_dipole_above_a_perfect_conductor():
    """r_p = 1 gives the field of an equal dipole at the mirror position, with retardation."""
    nu, height, z = 1000.0, 60.0, 40.0
    x, field = dipole_field(Stack([], -1e14), nu, 800.0, height, z, n=61)
    k = 2 * np.pi * nu * 1e-7
    R = np.sqrt(x**2 + x[:, None] ** 2 + (height + z) ** 2)
    c2 = ((height + z) / R) ** 2
    exact = np.exp(1j * k * R) * (k**2 * (1 - c2) / R + (3 * c2 - 1) * (1 / R**3 - 1j * k / R**2))
    assert np.abs(field - exact).max() < 1e-6 * np.abs(exact).max()


@pytest.mark.parametrize("stack, nu, size", [
    (Stack([graphene(0.4), Layer(hbn, 30)], sio2), 1000.0, 1500.0),
    (Stack([Layer(hbn, 40)], 2.1), 1480.0, 3000.0),
    (Stack([Layer(hbn, 40)], 2.1), 795.0, 1500.0),
    (Stack([graphene(0.3)], 2.1, superstrate=2.0), 900.0, 1500.0)])
def test_isotropic_stacks_match_the_hankel_integral(stack, nu, size):
    height = 40.0
    x, field = dipole_field(stack, nu, size, height, n=101)
    k = 2 * np.pi * nu * 1e-7 * np.sqrt(stack.superstrate)
    # q = k sin t below the light line and k cosh t above it remove the singularity of 1 / kz.
    t = (np.arange(4000) + 0.5) / 4000 * np.pi / 2
    u = (np.arange(200_000) + 0.5) / 200_000 * np.arccosh(26 / height / k)
    q = np.concatenate([k * np.sin(t), k * np.cosh(u)])
    kz = np.concatenate([k * np.cos(t) + 0j, 1j * k * np.sinh(u)])
    measure = np.concatenate([k * np.cos(t) * (t[1] - t[0]), k * np.sinh(u) * (u[1] - u[0])])
    weight = 1j * q**3 / kz * stack.rp(nu, q) * np.exp(1j * kz * height) * measure
    for i, j in ((50, 50), (50, 57), (50, 80), (50, 100), (20, 75), (0, 0)):
        exact = np.sum(weight * j0(q * np.hypot(x[i], x[j])))
        assert abs(field[i, j] - exact) < 5e-5 * np.abs(field).max()


@pytest.mark.parametrize("stack, nu", [
    (Stack([Layer(moo3, 150)], sio2), 910.0),
    (Stack([Layer(moo3, 100), Layer(moo3, 100, twist=65)], sio2), 910.0),
    (Stack([Sheet((2e-6 + 3e-5j, 3e-6 + 6e-5j, 1e-5), 20), Layer(moo3, 100)], 2.1), 980.0)])
def test_anisotropic_stacks_match_polar_integration(stack, nu):
    height = 80.0
    x, field = dipole_field(stack, nu, 4000.0, height, n=81)
    k = 2 * np.pi * nu * 1e-7
    phi = np.arange(1440) * 2 * np.pi / 1440
    t, dt = (np.arange(300) + 0.5) / 300 * np.pi / 2, np.pi / 600
    u, du = (np.arange(2500) + 0.5) / 2500 * np.arccosh(26 / height / k), np.arccosh(26 / height / k) / 2500
    q = np.concatenate([k * np.sin(t), k * np.cosh(u)])
    kz = np.concatenate([k * np.cos(t) + 0j, 1j * k * np.sinh(u)])
    measure = np.concatenate([k * np.cos(t) * dt, k * np.sinh(u) * du])
    r = stack.rp(nu, q, np.degrees(phi[:720, None]))
    weight = 1j * q**3 / kz * np.exp(1j * kz * height) * measure * np.concatenate([r, r]) / len(phi)
    for i, j in ((40, 40), (40, 52), (46, 52), (52, 40), (30, 55)):
        exact = np.sum(weight * np.exp(1j * q * (np.cos(phi)[:, None] * x[j] + np.sin(phi)[:, None] * x[i])))
        assert abs(field[i, j] - exact) < 2e-5 * np.abs(field).max()


def test_waves_have_the_wavelength_and_decay_of_the_mode():
    """Far from the dipole the map is a single cylindrical wave, exp(i q r) / sqrt(r)."""
    stack, nu = Stack([graphene(0.4)], 2.1), 900.0
    (mode,) = find_modes(stack, nu, (0.01, 0.2))
    x, field = dipole_field(stack, nu, 5000.0, 50.0, n=501)
    along = field[250, 300:461]
    r = x[300:461]
    phase = np.polyfit(r, np.unwrap(np.angle(along)), 1)[0]
    decay = -np.polyfit(r, np.log(np.abs(along) * np.sqrt(r)), 1)[0]
    assert 2 * np.pi / phase == pytest.approx(mode.wavelength[0], rel=2e-3)
    assert 1 / decay == pytest.approx(mode.propagation_length[0], rel=1e-2)


def test_symmetry_and_sampling():
    stack = lambda a: Stack([Layer(moo3, 100, a), Layer(moo3, 60, a + 50)], sio2)
    x, field = dipole_field(stack(10), 910.0, 3000.0, 60.0, n=101)
    size = np.abs(field).max()
    assert np.allclose(field, field[::-1, ::-1], atol=1e-6 * size)  # half turn
    turned = dipole_field(stack(100), 910.0, 3000.0, 60.0, n=101)[1]
    assert np.allclose(turned, field.T[:, ::-1], atol=2e-5 * size)  # quarter turn of the whole stack
    finer = dipole_field(stack(10), 910.0, 3000.0, 60.0, n=201)[1]
    assert np.allclose(finer[::2, ::2], field, atol=2e-5 * size)
    even_x, even = dipole_field(stack(10), 910.0, 3000.0, 60.0, n=100)
    assert even_x[0] == -1500 and even_x[-1] == 1500 and np.allclose(even, even[::-1, ::-1], atol=1e-6 * size)


def test_plot_field():
    import matplotlib
    matplotlib.use("Agg")
    ax = plot_field(Stack([graphene(0.4)], 2.0), 900.0, 1000.0, 40.0, n=41)
    values = np.asarray(ax.collections[0].get_array())
    field = dipole_field(Stack([graphene(0.4)], 2.0), 900.0, 1000.0, 40.0, n=41)[1].real
    assert np.allclose(values.ravel() * np.percentile(np.abs(field), 97), field.ravel())


def test_field_input():
    stack = Stack([graphene(0.4)], 2.0)
    with pytest.raises(ValueError, match="above the surface"):
        dipole_field(stack, 900.0, 1000.0, 0.0)
    with pytest.raises(ValueError, match="Increase height"):
        dipole_field(Stack([Sheet(1e-4j + 1e-9)], 2.0), 900.0, 1e5, 1.0)
