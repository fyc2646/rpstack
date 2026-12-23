# Verification

The tests run on every push, on Python 3.10 and 3.13. Each result is compared with an independent calculation or an
exact limit.

| Reference | What it covers | Agreement |
|---|---|---|
| [NearFieldOptics](https://github.com/asmcleod/NearFieldOptics), `LayeredMediaTM` | hBN, polar films and graphene; six stacks, q up to 0.3 nm⁻¹ | 1×10⁻¹¹, for \|r_p\| up to 27 |
| Berreman 4×4 matrix exponential | twisted α-MoO₃, hBN and anisotropic sheets with a Hall part; all four coefficients | 1×10⁻⁷ relative (tolerance) |
| [PyMoosh](https://github.com/AnMoreau/PyMoosh) 4.0.1 | transparent twisted biaxial films in vacuum | 1×10⁻¹⁰ (tolerance) |
| Quasi-static mode formula, Dai et al., *Science* **343**, 1125 (2014) | hBN film modes in both bands | 0.5 % (tolerance) |
| Numerical Lindhard integral | nonlocal graphene | 0.2 % (tolerance) |
| Numerically diagonalized Dirac Hamiltonian | graphene at 12 T, σ_xx and σ_xy | 1×10⁻⁴ relative (tolerance) |
| Explicit matrices: diagonalized Hamiltonian and exp(iqx) | graphene at 7–12 T, q up to 0.25 nm⁻¹ | 0.4 % (tolerance) |
| Classical Bernstein resonances, J_l(qR)² at every multiple of the cyclotron frequency | graphene at high filling and finite q | 0.3 % of the peak (tolerance) |
| Brute-force momentum sum of the four-band Kubo formula | bilayer graphene, doped and biased | 0.002 e²/4ħ (tolerance) |
| Closed-form absorption, Abergel and Fal'ko 2007 | undoped bilayer graphene | 0.3 % (tolerance) |
| Newton's equation for electrons in a field | anisotropic electron gas | 1×10⁻⁶ relative (tolerance) |
| Quantum Hall plateaus, 2e²/h × (1, 3, 5) | static σ_xy | 1×10⁻⁵ relative (tolerance) |

Mode finder:

| Reference | What it covers | Agreement |
|---|---|---|
| Phase winding of the Berreman determinant | number of modes in hBN, graphene/hBN, twisted α-MoO₃ and Hall stacks | equal at all 25 test points |
| Surface plasmon of a metal, slab waveguide modes, Drude graphene | exact dispersion relations with retardation | 1×10⁻⁹ relative (tolerance) |
| Rational fit to r_p at real momenta only | nonlocal graphene, magnetic field, backward waves, biaxial substrate | 1×10⁻⁶ relative (tolerance) |

A longer run on 4231 random stacks found every mode the determinant counts except seven, which leave no trace in r_p (relative
residue below 2×10⁻⁵).

Launched waves:

| Reference | What it covers | Agreement |
|---|---|---|
| Image dipole over a perfect conductor | exact, with retardation | 1×10⁻⁶ of the peak (tolerance) |
| Direct Hankel and polar integration | graphene, hBN, α-MoO₃, twisted and Hall stacks | 5×10⁻⁵ of the peak (tolerance) |
| Mode finder | wavelength and decay of the launched wave | 0.2 % and 1 % (tolerance) |

Materials: each preset has its absorption peaks and zero crossings at the TO and LO wavenumbers printed in its source.
Polariton wavelengths measured by s-SNOM in two of the papers compare as follows, on 300 nm SiO₂ on Si:

| Sample | Measured | Calculated | Frequency shift that closes the gap |
|---|---|---|---|
| h¹⁰B¹⁵N, 51 nm, 1446 cm⁻¹ | 1580 nm | 1467 nm | −5 cm⁻¹ |
| h¹¹B¹⁵N, 57 nm, 1406 cm⁻¹ | 1460 nm | 1634 nm | +7 cm⁻¹ |
| V₂O₅, 105 nm, 1026 cm⁻¹, [100] | 915 nm | 963 nm | −0.5 cm⁻¹ |
| V₂O₅, 105 nm, 1026 cm⁻¹, [001] | 800 nm | 1007 nm | −3 cm⁻¹ |

The calculation puts the longer V₂O₅ wavelength along [001], the measurement along [100]. The two directions differ by less
than the effect of a 3 cm⁻¹ shift.

"Tolerance" marks the limit set in the test; the actual difference is smaller. Other tests cover energy conservation, Fresnel
and Brewster limits, rotation of the whole stack, field reversal, and finite results at very large q.

## Repeat it

```bash
pip install -e ".[test]"
pytest
```

The PyMoosh test is skipped unless PyMoosh is installed.

NearFieldOptics is not on PyPI, so its comparison is a separate script,
[`compare_nearfieldoptics.py`](../verification/compare_nearfieldoptics.py). Its first lines explain the setup.

## Notes on the comparisons

- NearFieldOptics has two solvers. The comparison uses `LayeredMediaTM`. The recursion in `LayeredMedia` assumes that a layer
  interface reflects equally from both sides, up to a sign. A conductive sheet breaks that, so the two solvers differ
  when a sheet lies above a finite layer. `rpstack`, `LayeredMediaTM` and a direct solve of the interface conditions agree.
- The PyMoosh comparison is limited to transparent films between vacuum half spaces, the range where its anisotropic
  solver applies.
