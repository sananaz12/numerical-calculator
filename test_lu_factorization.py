
from lu_factorization.lu_factorization import lu_factorization

A = [
    [2, 1, 1],
    [4, 3, 3],
    [8, 7, 9]
]

L, U = lu_factorization(A)

print("LU Factorization")

print("\nOriginal Matrix:")
for row in A:
    print(row)

print("\nLower Triangular Matrix (L):")
for row in L:
    print(row)

print("\nUpper Triangular Matrix (U):")
for row in U:
    print(row)
