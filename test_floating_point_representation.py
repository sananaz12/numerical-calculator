
from floating_point_representation.floating_point_representation import floating_point_representation

number = 10.5

result = floating_point_representation(number)

print("Testing Floating Point Representation")
print("Number:", result["Number"])
print("Binary:", result["Binary"])
print("Sign:", result["Sign"])
print("Exponent:", result["Exponent"])
print("Mantissa:", result["Mantissa"])
