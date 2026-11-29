
def matrix_inversion(A):

    n = len(A)

    if n < 1 or n > 4:
        raise ValueError("Matrix size must be between 1x1 and 4x4")

    for row in A:
        if len(row) != n:
            raise ValueError("Matrix must be square")

    # Create augmented matrix
    aug = []

    for i in range(n):
        row = []

        for j in range(n):
            row.append(float(A[i][j]))

        for j in range(n):
            if i == j:
                row.append(1.0)
            else:
                row.append(0.0)

        aug.append(row)

    # Gauss-Jordan elimination
    for i in range(n):

        if aug[i][i] == 0:
            for k in range(i + 1, n):
                if aug[k][i] != 0:
                    aug[i], aug[k] = aug[k], aug[i]
                    break
            else:
                raise ValueError("Matrix is singular")

        pivot = aug[i][i]

        for j in range(2 * n):
            aug[i][j] = aug[i][j] / pivot

        for k in range(n):
            if k != i:
                factor = aug[k][i]

                for j in range(2 * n):
                    aug[k][j] = aug[k][j] - factor * aug[i][j]

    # Extract inverse matrix
    inverse = []

    for i in range(n):
        row = []

        for j in range(n, 2 * n):
            row.append(aug[i][j])

        inverse.append(row)

    return inverse
