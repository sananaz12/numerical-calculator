
from gauss_forward.gauss_forward import gauss_forward

x_values = [-2, -1, 0, 1, 2]
y_values = [4, 1, 0, 1, 4]

x = 0.5

result = gauss_forward(x_values, y_values, x)

print("Testing Gauss Forward Interpolation")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Required X:", x)
print("Result:", result)
