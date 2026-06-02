from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from Gauss_Seidel_Iteration import gauss_seidel
from Jacobi_Iteration import jacobi
from SOR_Iteration import sor


def main():
    A = np.array(
        [
            [4.0, 1.0, 0.0],
            [1.0, 4.0, 1.0],
            [0.0, 1.0, 3.0],
        ]
    )
    b = np.array([15.0, 8.0, 13.0])
    x0 = np.zeros(3)

    tol = 1e-10
    maxiter = 200
    omega = 1.1

    methods = [
        ("Jacobi", jacobi, {"A": A, "b": b, "x0": x0, "tol": tol, "maxiter": maxiter}),
        (
            "Gauss-Seidel",
            gauss_seidel,
            {"A": A, "b": b, "x0": x0, "tol": tol, "maxiter": maxiter},
        ),
        (
            "SOR",
            sor,
            {"A": A, "b": b, "x0": x0, "omega": omega, "tol": tol, "maxiter": maxiter},
        ),
    ]

    plt.figure(figsize=(8, 5))

    for label, method, kwargs in methods:
        x, iterations, relresid, history = method(return_history=True, **kwargs)
        steps = np.arange(1, len(history) + 1)
        plt.semilogy(steps, history, marker="o", linewidth=1.6, markersize=4, label=label)
        print(f"{label}: iterations={iterations}, final residual={relresid:.3e}, x={x}")

    plt.xlabel("Iteration")
    plt.ylabel("Relative residual")
    plt.title("Convergence of Iterative Methods")
    plt.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    plt.legend()
    plt.tight_layout()

    output_path = Path(__file__).with_name("convergence_comparison.png")
    plt.savefig(output_path, dpi=200)
    print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    main()
