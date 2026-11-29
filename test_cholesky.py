
from cholesky_factorization.cholesky_factorization import cholesky_factorization

A = [
    [4, 12, -16],
    [12, 37, -43],
    [-16, -43, 98]
]

L = cholesky_factorization(A)

print("Cholesky Factorization")

print("\nOriginal Matrix:")
for row in A:
    print(row)

print("\nLower Triangular Matrix (L):")
for row in L:
    print(row)
