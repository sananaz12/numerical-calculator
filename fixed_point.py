def fixed_point_method(g, initial_guess, tolerance=0.0001, max_iterations=100):

    x = initial_guess
    iterations = 0

    while iterations < max_iterations:

        new_x = g(x)

        if abs(new_x - x) < tolerance:
            return new_x, iterations + 1

        x = new_x
        iterations = iterations + 1

    return x, iterations