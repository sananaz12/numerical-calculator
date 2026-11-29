from spline_interpolation.spline_interpolation import spline_interpolation

x_values = [0, 1, 2, 3, 4]
y_values = [0, 1, 4, 9, 16]

result = spline_interpolation(x_values, y_values, 2.5)

print("Spline Interpolation Result:", result)