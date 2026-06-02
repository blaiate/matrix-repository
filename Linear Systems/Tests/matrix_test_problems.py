from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatrixProblem:
    name: str
    A: np.ndarray
    b: np.ndarray
    x0: np.ndarray
    x_true: np.ndarray
    is_spd: bool
    description: str


def _build_solution_vector(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n)


def build_spd_dense(n, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = M.T @ M
    A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)
    x_true = _build_solution_vector(n, seed + 10_000)
    b = A @ x_true
    return MatrixProblem(
        name="spd_dense",
        A=A,
        b=b,
        x0=np.zeros(n),
        x_true=x_true,
        is_spd=True,
        description="Dense symmetric positive definite matrix.",
    )


def build_tridiagonal_spd(n, seed=0):
    A = np.zeros((n, n), dtype=float)
    np.fill_diagonal(A, 2.0)
    np.fill_diagonal(A[1:], -1.0)
    np.fill_diagonal(A[:, 1:], -1.0)

    x_true = _build_solution_vector(n, seed + 20_000)
    b = A @ x_true
    return MatrixProblem(
        name="tridiagonal_spd",
        A=A,
        b=b,
        x0=np.zeros(n),
        x_true=x_true,
        is_spd=True,
        description="Tridiagonal SPD matrix from the 1D Poisson operator.",
    )


def build_hilbert(n, seed=0):
    i = np.arange(1, n + 1, dtype=float)
    A = 1.0 / (i[:, None] + i[None, :] - 1.0)

    x_true = _build_solution_vector(n, seed + 30_000)
    b = A @ x_true
    return MatrixProblem(
        name="hilbert",
        A=A,
        b=b,
        x0=np.zeros(n),
        x_true=x_true,
        is_spd=True,
        description="Hilbert matrix: SPD but highly ill-conditioned.",
    )


def build_nonsymmetric_diagonally_dominant(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)

    x_true = _build_solution_vector(n, seed + 40_000)
    b = A @ x_true
    return MatrixProblem(
        name="nonsymmetric_diagonally_dominant",
        A=A,
        b=b,
        x0=np.zeros(n),
        x_true=x_true,
        is_spd=False,
        description="Nonsymmetric strictly diagonally dominant matrix.",
    )


STRUCTURE_BUILDERS = {
    "spd_dense": build_spd_dense,
    "tridiagonal_spd": build_tridiagonal_spd,
    "hilbert": build_hilbert,
    "nonsymmetric_diagonally_dominant": build_nonsymmetric_diagonally_dominant,
}


def available_structures():
    return list(STRUCTURE_BUILDERS)


def build_named_problem(structure_name, n, seed=0):
    if structure_name not in STRUCTURE_BUILDERS:
        names = ", ".join(available_structures())
        raise ValueError(f"Unknown structure '{structure_name}'. Available options: {names}")
    return STRUCTURE_BUILDERS[structure_name](n, seed=seed)
