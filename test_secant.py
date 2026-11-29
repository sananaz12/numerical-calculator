from roots.secant import secant_method

def f(x):
    return x**3 - 4*x - 9

root, iterations = secant_method(f, 2, 3)

print("Approximate Root:", root)
print("Iterations:", iterations)
print("Function Value:", f(root))