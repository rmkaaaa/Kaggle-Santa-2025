import ctypes as c
import numpy as np
from scipy.optimize import differential_evolution

lib = c.CDLL("./geometry.so")
lib.cost.argtypes = [np.ctypeslib.ndpointer(dtype=float, ndim=1)]
lib.cost.restype = c.c_double
bounds = [(.3,1.1),(-.7,.7),(-.6,.6),(.4,1.3),(-.65,.65),(-.1,1.3)]
if __name__ == "__main__":
    for seed in range(32):
        result = differential_evolution(lib.cost, bounds, seed=seed, tol=1e-7,
                                        popsize=12, maxiter=450, polish=False)
        print(result.fun, *result.x, flush=True)
