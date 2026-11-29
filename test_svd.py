
from svd.svd import svd_decomposition
import numpy as np
A = [
    [3, 1],
    [1, 3]
]

U, S, VT = svd_decomposition(A)

print("Singular Value Decomposition")

print("\nMatrix U:")
print(U)

print("\nSingular Values:")
print(S)

print("\nMatrix VT:")
print(VT)

print("\nVerification:")
print(U @ np.diag(S) @ VT)
