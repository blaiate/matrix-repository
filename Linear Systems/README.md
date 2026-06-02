# Linear Systems

This folder is the starting point of the `Matrix Repository` project for solving linear systems of the form

\[
Ax = b
\]

with both direct and iterative methods.

The goal of this part of the repository is not only to provide working code, but also to keep the implementations readable, reproducible, and useful for teaching, experimentation, and benchmarking.

## What is included

This module currently contains:

- Direct methods:
  - LU factorization with partial pivoting
  - Cholesky factorization
  - QR factorization by modified Gram-Schmidt
- Iterative methods:
  - Jacobi
  - Gauss-Seidel
  - SOR
- Test helpers and benchmark scripts
- Generated figures comparing convergence and computational cost

## Folder Structure

```text
Linear Systems/
|-- Direct Methods/
|   |-- LU_Method.py
|   |-- Cholesky_Method.py
|   `-- QR_Method.py
|-- Iterative Methods/
|   |-- Jacobi_Iteration.py
|   |-- Gauss_Seidel_Iteration.py
|   |-- SOR_Iteration.py
|   |-- SOR_didatic.py
|   |-- plot_convergence_comparison.py
|   |-- sor_didatic_example.py
|   `-- convergence_comparison.png
|-- Tests/
|   |-- compare_computational_costs.py
|   |-- matrix_test_problems.py
|   |-- plot_computational_costs.py
|   |-- computational_costs.csv
|   `-- computational_costs_by_structure.svg
`-- README.md
```

## Methods currently implemented

### Direct methods

Direct methods aim to obtain the solution in a finite sequence of algebraic operations.

#### LU factorization

LU decomposes the matrix into

\[
PA = LU
\]

where:

- `P` is a permutation matrix
- `L` is lower triangular
- `U` is upper triangular

This is one of the standard general-purpose methods for dense linear systems.

#### Cholesky factorization

For symmetric positive definite matrices, Cholesky writes

\[
A = LL^T
\]

This is usually cheaper and more specialized than LU, but it only applies to SPD matrices.

#### QR factorization

QR decomposes the matrix as

\[
A = QR
\]

where:

- `Q` is orthogonal
- `R` is upper triangular

This method is often numerically robust and is also useful beyond linear systems, for example in least-squares problems.

### Iterative methods

Iterative methods start from an initial guess `x0` and improve it step by step until the relative residual is small enough.

#### Jacobi

At each iteration, all components are updated from the previous iterate only.

#### Gauss-Seidel

Updates use the newest available values inside the same iteration, which often improves convergence compared with Jacobi.

#### SOR

SOR stands for Successive Over-Relaxation. It introduces a relaxation parameter `omega`:

- `omega = 1`: Gauss-Seidel
- `0 < omega < 1`: under-relaxation
- `1 < omega < 2`: over-relaxation

The repository contains both a compact implementation and a more explicit didactic version.

## About SPD matrices

The acronym `SPD` means `Symmetric Positive Definite`.

A matrix `A` is SPD when:

- `A = A^T`
- for every nonzero vector `x`, we have `x^T A x > 0`

SPD matrices are especially important because:

- Cholesky factorization requires them
- many physical and numerical models naturally produce them
- iterative methods often behave better on them than on arbitrary matrices

## Matrix families used in the benchmarks

The file `Tests/matrix_test_problems.py` defines reproducible test problems for several matrix structures:

- `spd_dense`
  - dense symmetric positive definite matrix
- `tridiagonal_spd`
  - the classic tridiagonal SPD matrix from the 1D Poisson operator
- `hilbert`
  - symmetric positive definite, but highly ill-conditioned
- `nonsymmetric_diagonally_dominant`
  - a nonsymmetric matrix where diagonal dominance helps iterative convergence

These examples are intentionally different so that the repository can illustrate both success cases and difficult numerical cases.

## Reproducibility and random matrices

Some test matrices are generated from pseudorandom numbers with a fixed seed. For example:

```python
def build_spd_dense(n, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = M.T @ M
    A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)
```

This does **not** mean the matrix is "not random". It means the matrix is **random but reproducible**:

- the construction is random-style
- the seed makes the result deterministic
- changing the seed produces another matrix of the same family

This is useful for fair comparisons, because all methods solve exactly the same instance.

## How computational cost is compared

The script `Tests/compare_computational_costs.py` compares methods using practical runtime and convergence information.

For each matrix family and each matrix size, the script records:

- `time_ms`
  - average wall-clock time in milliseconds
- `relresid`
  - relative residual
- `relerr`
  - relative error with respect to a known exact solution
- `iterations`
  - number of iterations for iterative methods
- `status`
  - whether the run converged, failed, or was skipped

This lets us compare:

- direct methods:
  - more work up front, usually one factorization and triangular solves
- iterative methods:
  - cheaper per step, but possibly many steps until convergence

## Running the benchmark

From the repository root:

```bash
python "Linear Systems/Tests/compare_computational_costs.py"
```

This generates:

- `Linear Systems/Tests/computational_costs.csv`

If you want to try different matrix families or sizes, edit the `structure_configs` block inside the benchmark file.

Example:

```python
structure_configs = [
    {"name": "spd_dense", "sizes": [20, 40, 80]},
    {"name": "tridiagonal_spd", "sizes": [20, 40, 80]},
    {"name": "hilbert", "sizes": [5, 8, 10]},
]
```

## Plotting the computational cost

The script `Tests/plot_computational_costs.py` reads the benchmark CSV and generates a didactic figure:

- one panel for each matrix family
- matrix size on the horizontal axis
- average runtime on a logarithmic vertical axis
- solid lines for direct methods
- dashed lines for iterative methods
- `X` markers when an iterative method reaches `maxiter` without convergence

Run:

```bash
python "Linear Systems/Tests/plot_computational_costs.py"
```

This generates:

- `Linear Systems/Tests/computational_costs_by_structure.svg`

## Figures

### Convergence comparison for iterative methods

![Convergence comparison](Iterative%20Methods/convergence_comparison.png)

### Computational cost by matrix family

![Computational cost by matrix family](Tests/computational_costs_by_structure.svg)

## Example: building a test problem

```python
from matrix_test_problems import build_named_problem

problem = build_named_problem("tridiagonal_spd", n=50, seed=123)

A = problem.A
b = problem.b
x0 = problem.x0
x_true = problem.x_true

print(problem.description)
print(problem.is_spd)
```

## Educational philosophy

This repository is being built as a public and evolving study resource. That means:

- implementations should stay readable
- tests should be reproducible
- examples should illustrate both easy and difficult cases
- documentation should explain the mathematics and the code together

Some methods here are written in a compact numerical style, and others are intentionally more verbose so that the mathematical steps remain visible in the code.

## Current limitations

- the implementations are designed for clarity, not high-performance production use
- the benchmark uses dense arrays, so it does not yet explore sparse linear algebra
- some difficult matrices, such as Hilbert matrices, quickly expose floating-point limitations
- iterative methods depend strongly on matrix structure, tolerance, and iteration limits

## Next directions

This is only the beginning of the `Matrix Repository`. Natural next steps include:

- more matrix factorizations
- sparse matrix support
- Krylov methods
- preconditioning
- eigenvalue algorithms
- better benchmarking and numerical stability studies

## License and contributions

If this repository becomes public on GitHub, this folder is ready to serve as a documented starting point for contributions, experiments, and classroom use.

Suggestions, corrections, and extensions are very welcome.
