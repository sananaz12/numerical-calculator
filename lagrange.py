
def lagrange_interpolation(x_values, y_values, x):

    n = len(x_values)

    result = 0

    for i in range(n):

        term = y_values[i]

        for j in range(n):

            if i != j:

                term = term * (x - x_values[j]) / (x_values[i] - x_values[j])

        result = result + term

    return result
