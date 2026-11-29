
def gauss_forward(x_values, y_values, x):

    n = len(y_values)

    h = x_values[1] - x_values[0]

    diff = [y_values.copy()]

    for i in range(1, n):
        row = []

        for j in range(n - i):
            value = diff[i - 1][j + 1] - diff[i - 1][j]
            row.append(value)

        diff.append(row)

    center = n // 2

    u = (x - x_values[center]) / h

    result = y_values[center]

    u_term = 1

    for i in range(1, n):

        if i % 2 == 1:
            index = center - i // 2
        else:
            index = center - i // 2

        if index < 0 or index >= len(diff[i]):
            break

        if i % 2 == 1:
            u_term = u_term * (u + (i - 1) // 2) / i
        else:
            u_term = u_term * (u - i // 2) / i

        result = result + u_term * diff[i][index]

    return result


x_values = [-2, -1, 0, 1, 2]
y_values = [4, 1, 0, 1, 4]

x = 0.5

answer = gauss_forward(x_values, y_values, x)

print("GAUSS FORWARD INTERPOLATION")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Required X:", x)
print("Interpolated Value:", answer)
