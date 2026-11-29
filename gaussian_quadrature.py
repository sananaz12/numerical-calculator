import numpy as np

def gaussian_quadrature(function, a, b, n):
    points, weights = np.polynomial.legendre.leggauss(n)

    transformed_points = (b - a) / 2 * points + (a + b) / 2

    result = 0

    for i in range(n):
        result += weights[i] * function(transformed_points[i])

    result = result * (b - a) / 2

    return result