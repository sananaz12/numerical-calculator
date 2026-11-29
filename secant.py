def secant_method(function, x0, x1, tolerance=0.0001, max_iterations=100):

    iterations = 0

    while iterations < max_iterations:

        f0 = function(x0)
        f1 = function(x1)

        if f1 - f0 == 0:
            raise ValueError("Division by zero in Secant Method.")

        new_x = x1 - f1 * (x1 - x0) / (f1 - f0)

        if abs(new_x - x1) < tolerance:
            return new_x, iterations + 1

        x0 = x1
        x1 = new_x

        iterations = iterations + 1

    return x1, iterations