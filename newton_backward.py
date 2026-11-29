
def newton_backward(x_values, y_values, x):

    n = len(y_values)

    h = x_values[1] - x_values[0]

    u = (x - x_values[-1]) / h

    diff = [y_values.copy()]

    for i in range(1, n):
        row = []

        for j in range(n - i):
            value = diff[i - 1][j + 1] - diff[i - 1][j]
            row.append(value)

        diff.append(row)

    result = y_values[-1]
    u_term = 1

    for i in range(1, n):
        u_term = u_term * (u + i - 1) / i

        result = result + u_term * diff[i][-1]

    return result


x_values = [1, 2, 3, 4]
y_values = [1, 8, 27, 64]

x = 3.5

answer = newton_backward(x_values, y_values, x)

print("NEWTON BACKWARD INTERPOLATION")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Required X:", x)
print("Interpolated Value:", answer)
