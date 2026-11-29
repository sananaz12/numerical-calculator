
def gradient_descent(gradient, initial_point, learning_rate, iterations, tolerance=0.000001):

    x = initial_point.copy()

    for step in range(iterations):

        grad = gradient(x)

        total = 0

        for value in grad:
            total = total + value * value

        if total ** 0.5 < tolerance:
            break

        new_x = []

        for i in range(len(x)):
            new_x.append(x[i] - learning_rate * grad[i])

        x = new_x

    return x
