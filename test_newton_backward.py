
from newton_backward.newton_backward import newton_backward

x_values = [1, 2, 3, 4]
y_values = [1, 8, 27, 64]

x = 3.5

result = newton_backward(x_values, y_values, x)

print("Testing Newton Backward Interpolation")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Required X:", x)
print("Result:", result)
