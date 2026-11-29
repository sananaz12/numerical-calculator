
from catastrophic_cancellation.catastrophic_cancellation import catastrophic_cancellation

result = catastrophic_cancellation(1.0000001, 1.0000000)

print("Testing Catastrophic Cancellation")

print("First Number:", result["First Number"])
print("Second Number:", result["Second Number"])
print("Direct Subtraction:", result["Direct Subtraction"])
