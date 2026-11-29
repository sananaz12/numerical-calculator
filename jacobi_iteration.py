
def jacobi_iteration(A, b, x, iterations):

    n = len(A)

    for step in range(iterations):

        new_x = [0.0 for i in range(n)]

        for i in range(n):

            total = 0

            for j in range(n):

                if i != j:
                    total = total + A[i][j] * x[j]

            new_x[i] = (b[i] - total) / A[i][i]

        x = new_x

    return x
