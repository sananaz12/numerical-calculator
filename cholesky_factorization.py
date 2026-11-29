
def cholesky_factorization(A):

    n = len(A)

    L = [[0.0 for j in range(n)] for i in range(n)]

    for i in range(n):

        for j in range(i + 1):

            total = 0

            for k in range(j):
                total = total + L[i][k] * L[j][k]

            if i == j:

                value = A[i][i] - total

                if value <= 0:
                    raise ValueError("Matrix must be positive definite")

                L[i][j] = value ** 0.5

            else:

                L[i][j] = (A[i][j] - total) / L[j][j]

    return L
