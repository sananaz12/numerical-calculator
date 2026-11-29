from simpsons_rule.simpsons_rule import simpsons_rule

def function(x):
    return x**2

a = 0
b = 2
n = 4

result = simpsons_rule(function, a, b, n)

print("Simpson's Rule Result:", result)