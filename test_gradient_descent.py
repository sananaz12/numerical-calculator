
from gradient_descent.gradient_descent import gradient_descent


def gradient(point):

    x = point[0]
    y = point[1]

    return [
        2 * (x - 3),
        2 * (y + 2)
    ]


initial_point = [0, 0]

result = gradient_descent(
    gradient,
    initial_point,
    0.1,
    100
)

print("Gradient Descent")

print("\nMinimum Point:")
print(result)
