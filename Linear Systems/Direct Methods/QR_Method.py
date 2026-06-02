import numpy as np


def _backward_substitution(U, y):
    n = len(y)
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        if np.isclose(U[i, i], 0.0):
            raise ValueError("Matrix is rank deficient; backward substitution cannot proceed.")
        x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]

    return x


def qr_solve(A, b, return_factors=False):
    """
    Solve the linear system Ax = b using a QR factorization by modified Gram-Schmidt.

    Parameters
    ----------
    A : array_like, shape (n, n)
        Coefficient matrix.
    b : array_like, shape (n,)
        Right-hand side vector.
    return_factors : bool, optional
        If True, also return the matrices Q and R.

    Returns
    -------
    x : ndarray
        Approximate solution of Ax = b.
    relresid : float
        Relative residual ||b - Ax||_2 / ||b||_2.
    Q, R : ndarray, optional
        QR factors, returned only if return_factors=True.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    n = A.shape[0]

    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")
    if b.shape != (n,):
        raise ValueError("b must be a vector of length n.")

    Q = np.zeros_like(A)
    R = np.zeros_like(A)
    V = A.copy()

    for k in range(n):
        R[k, k] = np.linalg.norm(V[:, k], 2)
        if np.isclose(R[k, k], 0.0):
            raise ValueError("Matrix is rank deficient; QR factorization cannot proceed.")

        Q[:, k] = V[:, k] / R[k, k]

        for j in range(k + 1, n):
            R[k, j] = np.dot(Q[:, k], V[:, j])
            V[:, j] = V[:, j] - R[k, j] * Q[:, k]

    y = Q.T @ b
    x = _backward_substitution(R, y)

    b_norm = np.linalg.norm(b, 2)
    if b_norm == 0:
        b_norm = 1.0

    relresid = np.linalg.norm(b - A @ x, 2) / b_norm

    if return_factors:
        return x, relresid, Q, R
    return x, relresid
