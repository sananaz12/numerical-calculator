
from round_off_error.round_off_error import round_off_error

result = round_off_error(3.14159265, 3)

print("Testing Round-off Error")

print("Original Number:", result["Original Number"])
print("Rounded Number:", result["Rounded Number"])
print("Decimal Places:", result["Decimal Places"])
print("Round-off Error:", result["Round-off Error"])
