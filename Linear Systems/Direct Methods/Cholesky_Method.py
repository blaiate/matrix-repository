import numpy as np


def _forward_substitution(L, b):
    n = len(b)
    y = np.zeros(n, dtype=float)

    for i in range(n):
        if L[i, i] == 0:
            raise ValueError("Matrix has a zero on its diagonal; forward substitution cannot proceed.")
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]

    return y


def _backward_substitution(U, y):
    n = len(y)
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        if U[i, i] == 0:
            raise ValueError("Matrix has a zero on its diagonal; backward substitution cannot proceed.")
        x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]

    return x


def cholesky_solve(A, b, return_factor=False):
    """
    Solve the linear system Ax = b using the Cholesky factorization A = L L^T.

    Parameters
    ----------
    A : array_like, shape (n, n)
        Symmetric positive definite coefficient matrix.
    b : array_like, shape (n,)
        Right-hand side vector.
    return_factor : bool, optional
        If True, also return the lower triangular factor L.

    Returns
    -------
    x : ndarray
        Approximate solution of Ax = b.
    relresid : float
        Relative residual ||b - Ax||_2 / ||b||_2.
    L : ndarray, optional
        Lower triangular Cholesky factor, returned only if return_factor=True.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    n = A.shape[0]

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")
    if b.shape != (n,):
        raise ValueError("b must be a vector of length n.")
    if not np.allclose(A, A.T):
        raise ValueError("Cholesky factorization requires a symmetric matrix.")

    L = np.zeros_like(A)

    for i in range(n):
        for j in range(i + 1):
            sum_term = np.dot(L[i, :j], L[j, :j])

            if i == j:
                value = A[i, i] - sum_term
                if value <= 0:
                    raise ValueError("Matrix is not positive definite; Cholesky cannot proceed.")
                L[i, j] = np.sqrt(value)
            else:
                L[i, j] = (A[i, j] - sum_term) / L[j, j]

    y = _forward_substitution(L, b)
    x = _backward_substitution(L.T, y)

    b_norm = np.linalg.norm(b, 2)
    if b_norm == 0:
        b_norm = 1.0

    relresid = np.linalg.norm(b - A @ x, 2) / b_norm

    if return_factor:
        return x, relresid, L
    return x, relresid
