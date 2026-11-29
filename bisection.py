def bisection_method(function, a, b, tolerance=0.0001, max_iterations=100):

    if function(a) * function(b) >= 0:
        raise ValueError("Function must have opposite signs at a and b")

    iterations = 0

    while (b - a) / 2 > tolerance and iterations < max_iterations:

        midpoint = (a + b) / 2

        if function(midpoint) == 0:
            return midpoint, iterations

        elif function(a) * function(midpoint) < 0:
            b = midpoint

        else:
            a = midpoint

        iterations = iterations + 1

    root = (a + b) / 2

    return root, iterations