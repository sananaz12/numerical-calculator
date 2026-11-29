
def floating_point_errors(a, b, expected):

    result = a + b

    error = abs(result - expected)

    return {
        "First Number": a,
        "Second Number": b,
        "Actual Result": result,
        "Expected Result": expected,
        "Error": error,
        "Equal": result == expected
    }


result = floating_point_errors(0.1, 0.2, 0.3)

print("FLOATING POINT ERRORS")
print("First Number:", result["First Number"])
print("Second Number:", result["Second Number"])
print("Actual Result:", result["Actual Result"])
print("Expected Result:", result["Expected Result"])
print("Error:", result["Error"])
print("Are Both Equal:", result["Equal"])
