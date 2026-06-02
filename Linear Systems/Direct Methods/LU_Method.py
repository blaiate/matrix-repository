import numpy as np


def _forward_substitution(L, b):
    n = len(b)
    y = np.zeros(n, dtype=float)

    for i in range(n):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])

    return y


def _backward_substitution(U, y):
    n = len(y)
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        if U[i, i] == 0:
            raise ValueError("Matrix is singular; backward substitution cannot proceed.")
        x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]

    return x


def lu_solve(A, b, return_factors=False):
    """
    Solve the linear system Ax = b using LU factorization with partial pivoting.

    Parameters
    ----------
    A : array_like, shape (n, n)
        Coefficient matrix.
    b : array_like, shape (n,)
        Right-hand side vector.
    return_factors : bool, optional
        If True, also return P, L, and U such that P @ A = L @ U.

    Returns
    -------
    x : ndarray
        Approximate solution of Ax = b.
    relresid : float
        Relative residual ||b - Ax||_2 / ||b||_2.
    P, L, U : ndarray, optional
        Factorization matrices, returned only if return_factors=True.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    n = A.shape[0]

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")
    if b.shape != (n,):
        raise ValueError("b must be a vector of length n.")

    U = A.copy()
    L = np.eye(n, dtype=float)
    P = np.eye(n, dtype=float)

    for k in range(n - 1):
        pivot_row = k + np.argmax(np.abs(U[k:, k]))

        if np.isclose(U[pivot_row, k], 0.0):
            raise ValueError("Matrix is singular; LU factorization cannot proceed.")

        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            P[[k, pivot_row], :] = P[[pivot_row, k], :]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
            U[i, k] = 0.0

    if np.isclose(U[-1, -1], 0.0):
        raise ValueError("Matrix is singular; LU factorization cannot proceed.")

    pb = P @ b
    y = _forward_substitution(L, pb)
    x = _backward_substitution(U, y)

    b_norm = np.linalg.norm(b, 2)
    if b_norm == 0:
        b_norm = 1.0

    relresid = np.linalg.norm(b - A @ x, 2) / b_norm

    if return_factors:
        return x, relresid, P, L, U
    return x, relresid
