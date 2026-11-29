
from qr_factorization.qr_factorization import qr_factorization

A = [
    [1, 1],
    [1, 0],
    [0, 1]
]

Q, R = qr_factorization(A)

print("QR Factorization")

print("\nMatrix Q:")
for row in Q:
    print(row)

print("\nMatrix R:")
for row in R:
    print(row)
