
from hermite import hermite_interpolation


# Test Data
x_values = [1, 2]
y_values = [1, 4]
dy_values = [2, 4]

# Point where interpolation is required
x = 1.5

# Call Hermite Interpolation
result = hermite_interpolation(
    x_values,
    y_values,
    dy_values,
    x
)

print("Hermite Interpolation Test")
print("--------------------------")
print("X Values:", x_values)
print("Y Values:", y_values)
print("Derivative Values:", dy_values)
print("Interpolation Point:", x)
print("Interpolated Result:", result)

# Expected result = 2.375
if abs(result - 2.375) < 1e-6:
    print("Test Passed!")
else:
    print("Test Failed!")
