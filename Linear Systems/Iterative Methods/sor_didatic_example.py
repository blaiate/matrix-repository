import numpy as np

from SOR_didatic import sor_didactic


A = np.array(
    [
        [4, 1, 0],
        [1, 4, 1],
        [0, 1, 3],
    ],
    dtype=float,
)

b = np.array([15, 8, 13], dtype=float)
x0 = np.zeros(3)

omega = 1.1

x, iters, relresid = sor_didactic(A, b, x0, omega)

print("x =", x)
print("iterations =", iters)
print("relative residual =", relresid)
