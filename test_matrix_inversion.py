
from matrix_inversion.matrix_inversion import matrix_inversion

A = [
    [4, 7],
    [2, 6]
]

result = matrix_inversion(A)

print("Matrix Inversion")

print("\nOriginal Matrix:")
for row in A:
    print(row)

print("\nInverse Matrix:")
for row in result:
    print(row)
