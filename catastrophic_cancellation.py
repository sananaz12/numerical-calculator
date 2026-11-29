
def catastrophic_cancellation(a, b):

    direct_result = a - b

    print_result = {
        "First Number": a,
        "Second Number": b,
        "Direct Subtraction": direct_result
    }

    return print_result


result = catastrophic_cancellation(1.0000001, 1.0000000)

print("CATASTROPHIC CANCELLATION")
print("First Number:", result["First Number"])
print("Second Number:", result["Second Number"])
print("Direct Subtraction:", result["Direct Subtraction"])
