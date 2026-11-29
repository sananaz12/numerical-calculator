
from truncation_error.truncation_error import truncation_error

result = truncation_error(3.14159265, 3)

print("Testing Truncation Error")

print("Original Number:", result["Original Number"])
print("Truncated Number:", result["Truncated Number"])
print("Decimal Places:", result["Decimal Places"])
print("Truncation Error:", result["Truncation Error"])
