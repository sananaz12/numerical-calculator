def gaussian_elimination(A, B):

    n = len(B)

    for i in range(n):

        for j in range(i + 1, n):

            factor = A[j][i] / A[i][i]

            for k in range(i, n):
                A[j][k] = A[j][k] - factor * A[i][k]

            B[j] = B[j] - factor * B[i]

    x = [0] * n

    for i in range(n - 1, -1, -1):

        total = B[i]

        for j in range(i + 1, n):
            total = total - A[i][j] * x[j]

        x[i] = total / A[i][i]

    return x