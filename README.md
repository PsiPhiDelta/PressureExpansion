# Pressure derivatives in thermal field theories: code and data

Code and data accompanying

> H. Gholami, *On the calculation of higher-order pressure derivatives in thermal field theories*,
> [arXiv:2501.05192](https://arxiv.org/abs/2501.05192).

In the models considered here, the pressure is minus the value of an effective potential at a
stationary point in internal variables (condensates, gaps, vector fields), which therefore depend
on the external variables (temperature, chemical potentials, external fields). The code computes
pressure derivatives of any order that include this dependence.

## Contents

| path | content |
|---|---|
| `code/` | Julia implementation, all model potentials of the paper, test suite, the scripts that produce every figure and table, and the numerical data shown in them. See [`code/README.md`](code/README.md). |
| `symbolic_pressure_derivatives.nb` | Mathematica notebook that derives symbolic expressions for pressure derivatives of any order from successive Jacobians, for one or two internal variables. |
| `NJL-2f.nb` | Mathematica notebook that applies these expressions to the two-flavor Nambu–Jona-Lasinio model. |

## Quick start

```sh
julia --project=code -e 'using Pkg; Pkg.instantiate()'
julia --project=code code/test/runtests.jl
```

[`code/README.md`](code/README.md) explains how to reproduce all figures and tables. A C++
implementation of the same method is available as [mfderiv](https://github.com/PsiPhiDelta/mfderiv).

## Citation

If you use this code or data, please cite the paper above. Citation metadata is in `CITATION.cff`.

## License

MIT, see `LICENSE`.

## Author

Hosein Gholami, University of Southampton and TU Darmstadt, H.Gholami@soton.ac.uk
