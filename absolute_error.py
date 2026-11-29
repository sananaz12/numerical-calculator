
def absolute_error(exact_value, approximate_value):

    error = abs(exact_value - approximate_value)

    return {
        "Exact Value": exact_value,
        "Approximate Value": approximate_value,
        "Absolute Error": error
    }


result = absolute_error(25, 24.5)

print("ABSOLUTE ERROR")
print("Exact Value:", result["Exact Value"])
print("Approximate Value:", result["Approximate Value"])
print("Absolute Error:", result["Absolute Error"])
