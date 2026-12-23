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
| Quantum Hall plateaus, 2e²/h × (1, 3, 5) | static σ_xy | 1×10⁻⁵ relative (tolerance) |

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
