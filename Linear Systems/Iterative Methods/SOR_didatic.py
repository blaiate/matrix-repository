import numpy as np


def sor_didactic(A, b, x0, omega, tol=1e-8, maxiter=1000, return_history=False):
    """
    Didactic implementation of SOR (Successive Over-Relaxation).

    This version is intentionally verbose and explicit, to clearly show how
    each term in the mathematical formula is translated into code.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)

    n = len(b)

    # Basic validation
    if A.shape != (n, n):
        raise ValueError("Matrix A must be square (n x n).")
    if b.shape != (n,):
        raise ValueError("Vector b must have length n.")
    if x.shape != (n,):
        raise ValueError("Initial guess x0 must have length n.")
    if np.any(np.diag(A) == 0):
        raise ValueError("Zero detected on diagonal of A; SOR cannot proceed.")
    if omega <= 0 or omega >= 2:
        raise ValueError("For standard SOR, omega should satisfy 0 < omega < 2.")

    b_norm = np.linalg.norm(b, 2)
    if b_norm == 0:
        b_norm = 1.0  # avoid division by zero

    history = []

    for k in range(1, maxiter + 1):
        x_old = x.copy()

        for i in range(n):
            # Sum over j < i uses updated values from the current iteration.
            sum_left = 0.0
            for j in range(i):
                sum_left += A[i, j] * x[j]

            # Sum over j > i uses values from the previous iteration.
            sum_right = 0.0
            for j in range(i + 1, n):
                sum_right += A[i, j] * x_old[j]

            # Gauss-Seidel update before applying relaxation.
            gs_update = (b[i] - sum_left - sum_right) / A[i, i]

            # Relaxed update step.
            x[i] = (1 - omega) * x_old[i] + omega * gs_update

        residual = b - A @ x
        relresid = np.linalg.norm(residual, 2) / b_norm
        history.append(relresid)

        if relresid < tol:
            if return_history:
                return x, k, relresid, history
            return x, k, relresid

    if return_history:
        return x, -1, relresid, history
    return x, -1, relresid
