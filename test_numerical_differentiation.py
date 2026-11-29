from numerical_differentiation.numerical_differentiation import numerical_differentiation

def function(x):
    return x**2

x = 3

result = numerical_differentiation(function, x)

print("Numerical Differentiation Result:", result)