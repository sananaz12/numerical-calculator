from trapezoidal_rule.trapezoidal_rule import trapezoidal_rule

def function(x):
    return x**2

a = 0
b = 2
n = 4

result = trapezoidal_rule(function, a, b, n)

print("Trapezoidal Rule Result:", result)