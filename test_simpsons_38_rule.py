from simpsons_38_rule.simpsons_38_rule import simpsons_38_rule

def function(x):
    return x**2

a = 0
b = 3
n = 3

result = simpsons_38_rule(function, a, b, n)

print("Simpson's 3/8 Rule Result:", result)