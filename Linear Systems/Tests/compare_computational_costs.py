from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter
import csv

import numpy as np

from matrix_test_problems import available_structures, build_named_problem


ROOT = Path(__file__).resolve().parents[1]


def load_function(relative_path, function_name, module_name):
    module_path = ROOT / relative_path
    spec = spec_from_file_location(module_name, module_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)


lu_solve = load_function(Path("DIrect Methods") / "LU_Method.py", "lu_solve", "lu_method_impl")
cholesky_solve = load_function(
    Path("DIrect Methods") / "Cholesky_Method.py",
    "cholesky_solve",
    "cholesky_method_impl",
)
qr_solve = load_function(Path("DIrect Methods") / "QR_Method.py", "qr_solve", "qr_method_impl")
jacobi = load_function(
    Path("Iterative Methods") / "Jacobi_Iteration.py",
    "jacobi",
    "jacobi_impl",
)
gauss_seidel = load_function(
    Path("Iterative Methods") / "Gauss_Seidel_Iteration.py",
    "gauss_seidel",
    "gauss_seidel_impl",
)
sor = load_function(
    Path("Iterative Methods") / "SOR_Iteration.py",
    "sor",
    "sor_impl",
)


def benchmark_method(method, kwargs, repeats):
    best_result = None
    total_time = 0.0

    for _ in range(repeats):
        start = perf_counter()
        result = method(**kwargs)
        total_time += perf_counter() - start
        best_result = result

    average_time_ms = 1000.0 * total_time / repeats
    return best_result, average_time_ms


def main():
    # Change this block to try different structures and sizes.
    # Hilbert matrices are SPD but very ill-conditioned, so smaller sizes are safer.
    structure_configs = [
        {"name": "spd_dense", "sizes": [20, 40, 80]},
        {"name": "tridiagonal_spd", "sizes": [20, 40, 80]},
        {"name": "hilbert", "sizes": [5, 8, 10]},
        {"name": "nonsymmetric_diagonally_dominant", "sizes": [20, 40, 80]},
    ]
    repeats = 3
    tol = 1e-8
    maxiter = 5000
    omega = 1.1

    methods = [
        ("LU", lu_solve, False),
        ("Cholesky", cholesky_solve, False),
        ("QR", qr_solve, False),
        ("Jacobi", jacobi, True),
        ("Gauss-Seidel", gauss_seidel, True),
        ("SOR", sor, True),
    ]

    rows = []

    print("Available matrix structures:")
    for name in available_structures():
        print(f"  - {name}")
    print()

    for structure_config in structure_configs:
        structure_name = structure_config["name"]
        sizes = structure_config["sizes"]

        for n in sizes:
            problem = build_named_problem(structure_name, n, seed=100 + n)
            A = problem.A
            b = problem.b
            x0 = problem.x0
            x_true = problem.x_true

            for name, method, is_iterative in methods:
                if name == "Cholesky" and not problem.is_spd:
                    rows.append(
                        {
                            "structure": structure_name,
                            "method": name,
                            "n": n,
                            "time_ms": float("nan"),
                            "relresid": float("nan"),
                            "relerr": float("nan"),
                            "iterations": -1,
                            "status": "skipped (needs SPD)",
                        }
                    )
                    continue

                kwargs = {"A": A, "b": b}
                if is_iterative:
                    kwargs.update({"x0": x0, "tol": tol, "maxiter": maxiter})
                    if name == "SOR":
                        kwargs["omega"] = omega

                try:
                    result, average_time_ms = benchmark_method(method, kwargs, repeats)

                    if is_iterative:
                        x, iterations, relresid = result
                        status = "ok" if iterations != -1 else "no convergence"
                    else:
                        x, relresid = result
                        iterations = 0
                        status = "ok"

                    solution_error = np.linalg.norm(x - x_true, 2) / np.linalg.norm(x_true, 2)
                except ValueError as exc:
                    average_time_ms = float("nan")
                    relresid = float("nan")
                    solution_error = float("nan")
                    iterations = -1
                    status = f"error: {exc}"

                rows.append(
                    {
                        "structure": structure_name,
                        "method": name,
                        "n": n,
                        "time_ms": average_time_ms,
                        "relresid": relresid,
                        "relerr": solution_error,
                        "iterations": iterations,
                        "status": status,
                    }
                )

    print("Comparison of direct and iterative methods")
    print(
        f"{'Structure':<34} {'Method':<14} {'n':>5} {'time (ms)':>12} {'relresid':>14} {'relerr':>14} {'iters':>8} {'status':>18}"
    )
    print("-" * 125)

    for row in rows:
        print(
            f"{row['structure']:<34} {row['method']:<14} {row['n']:>5d} {row['time_ms']:>12.3f} "
            f"{row['relresid']:>14.3e} {row['relerr']:>14.3e} {row['iterations']:>8d} {row['status']:>18}"
        )

    output_path = Path(__file__).with_name("computational_costs.csv")
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["structure", "method", "n", "time_ms", "relresid", "relerr", "iterations", "status"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
