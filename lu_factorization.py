
def lu_factorization(A):

    n = len(A)

    L = [[0.0 for j in range(n)] for i in range(n)]
    U = [[0.0 for j in range(n)] for i in range(n)]

    # Diagonal of L will be 1
    for i in range(n):
        L[i][i] = 1

    # Calculate U and L
    for i in range(n):

        # Calculate U
        for k in range(i, n):

            total = 0

            for j in range(i):
                total = total + L[i][j] * U[j][k]

            U[i][k] = A[i][k] - total

        # Calculate L
        for k in range(i + 1, n):

            total = 0

            for j in range(i):
                total = total + L[k][j] * U[j][i]

            if U[i][i] == 0:
                raise ValueError("LU Factorization not possible without pivoting")

            L[k][i] = (A[k][i] - total) / U[i][i]

    return L, U
