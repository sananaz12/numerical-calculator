
def hermite_interpolation(x_values, y_values, dy_values, x):

    n = len(x_values)

    if len(y_values) != n or len(dy_values) != n:
        raise ValueError("All input lists must have the same length.")

    z = []
    Q = [[0.0 for _ in range(2 * n)] for _ in range(2 * n)]

    for i in range(n):
        z.append(x_values[i])
        z.append(x_values[i])

        Q[2*i][0] = y_values[i]
        Q[2*i+1][0] = y_values[i]

        Q[2*i+1][1] = dy_values[i]

        if i == 0:
            Q[2*i][1] = dy_values[i]
        else:
            Q[2*i][1] = (
                Q[2*i][0] - Q[2*i-1][0]
            ) / (z[2*i] - z[2*i-1])

    for j in range(2, 2*n):
        for i in range(j, 2*n):
            Q[i][j] = (
                Q[i][j-1] - Q[i-1][j-1]
            ) / (z[i] - z[i-j])

    result = Q[0][0]
    product = 1

    for i in range(1, 2*n):
        product *= (x - z[i-1])
        result += Q[i][i] * product

    return result
