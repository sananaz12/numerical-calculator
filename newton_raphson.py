def newton_raphson(function, derivative, initial_guess, tolerance=0.0001, max_iterations=100):

    x = initial_guess
    iterations = 0

    while iterations < max_iterations:

        fx = function(x)
        dfx = derivative(x)

        if dfx == 0:
            raise ValueError("Derivative is zero. Cannot continue.")

        new_x = x - fx / dfx

        if abs(new_x - x) < tolerance:
            return new_x, iterations + 1

        x = new_x
        iterations = iterations + 1

    return x, iterations