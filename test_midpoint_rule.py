from midpoint_rule.midpoint_rule import midpoint_rule

def function(x):
    return x**2

a = 0
b = 2
n = 4

result = midpoint_rule(function, a, b, n)

print("Midpoint Rule Result:", result)