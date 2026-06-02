import numpy as np


def sor(A, b, x0, omega, tol=1e-8, maxiter=1000, return_history=False):
    """
    Solve the linear system Ax = b using the SOR iteration.

    Parameters
    ----------
    A : array_like, shape (n, n)
        Coefficient matrix.
    b : array_like, shape (n,)
        Right-hand side vector.
    x0 : array_like, shape (n,)
        Initial guess.
    omega : float
        Relaxation parameter. Usually 0 < omega < 2.
        - omega = 1 -> Gauss-Seidel
        - 0 < omega < 1 -> under-relaxation
        - 1 < omega < 2 -> over-relaxation
    tol : float, optional
        Tolerance for the relative residual.
    maxiter : int, optional
        Maximum number of iterations.
    return_history : bool, optional
        If True, also return the full relative residual history.

    Returns
    -------
    x : ndarray
        Approximate solution.
    iter_count : int
        Number of iterations used, or -1 if convergence was not reached.
    relresid : float
        Final relative residual ||b - Ax||_2 / ||b||_2.
    history : list[float], optional
        Relative residual history, returned only if return_history=True.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)

    n = A.shape[0]

    # Basic checks
    if A.shape != (n, n):
        raise ValueError("A must be a square matrix.")
    if b.shape != (n,):
        raise ValueError("b must be a vector of length n.")
    if x.shape != (n,):
        raise ValueError("x0 must be a vector of length n.")
    if np.any(np.diag(A) == 0):
        raise ValueError("A has a zero on its diagonal; SOR cannot proceed.")
    if omega <= 0 or omega >= 2:
        raise ValueError("For standard SOR, omega should satisfy 0 < omega < 2.")

    b_norm = np.linalg.norm(b, 2)
    if b_norm == 0:
        b_norm = 1.0  # avoid division by zero if b = 0

    history = []

    for k in range(1, maxiter + 1):
        x_old = x.copy()

        for i in range(n):
            # sum over j < i uses the updated values x[j]
            sigma1 = np.dot(A[i, :i], x[:i])

            # sum over j > i uses the old values x_old[j]
            sigma2 = np.dot(A[i, i + 1 :], x_old[i + 1 :])

            x[i] = (1 - omega) * x_old[i] + (omega / A[i, i]) * (b[i] - sigma1 - sigma2)

        relresid = np.linalg.norm(b - A @ x, 2) / b_norm
        history.append(relresid)

        if relresid < tol:
            if return_history:
                return x, k, relresid, history
            return x, k, relresid

    relresid = np.linalg.norm(b - A @ x, 2) / b_norm
    if return_history:
        return x, -1, relresid, history
    return x, -1, relresid
