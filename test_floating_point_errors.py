
from floating_point_errors.floating_point_errors import floating_point_errors

result = floating_point_errors(0.1, 0.2, 0.3)

print("Testing Floating Point Errors")

print("First Number:", result["First Number"])
print("Second Number:", result["Second Number"])
print("Actual Result:", result["Actual Result"])
print("Expected Result:", result["Expected Result"])
print("Error:", result["Error"])
print("Are Both Equal:", result["Equal"])
