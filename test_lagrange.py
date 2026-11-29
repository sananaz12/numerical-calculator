
from lagrange.lagrange import lagrange_interpolation

x_values = [1, 2, 4, 7]
y_values = [3, 6, 5, 10]

x = 3

answer = lagrange_interpolation(x_values, y_values, x)

print("Lagrange Interpolation")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Required X:", x)
print("Interpolated value:", answer)
