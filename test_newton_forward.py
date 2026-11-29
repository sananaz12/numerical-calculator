
from newton_forward.newton_forward import newton_forward

x_values = [1, 2, 3, 4]
y_values = [1, 8, 27, 64]

x = 1.5

result = newton_forward(x_values, y_values, x)

print("Testing Newton Forward Interpolation")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Required X:", x)
print("Result:", result)
