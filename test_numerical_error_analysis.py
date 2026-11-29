
from numerical_error_analysis.numerical_error_analysis import numerical_error_analysis

result = numerical_error_analysis(10, 9.8)

print("Testing Numerical Error Analysis")

print("Exact Value:", result["Exact Value"])
print("Approximate Value:", result["Approximate Value"])
print("Absolute Error:", result["Absolute Error"])
print("Relative Error:", result["Relative Error"])
print("Percentage Error:", result["Percentage Error"], "%")
