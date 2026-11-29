
def gauss_seidel_iteration(A, b, x, iterations):

    n = len(A)

    for step in range(iterations):

        for i in range(n):

            total = 0

            for j in range(n):

                if i != j:
                    total = total + A[i][j] * x[j]

            x[i] = (b[i] - total) / A[i][i]

    return x
