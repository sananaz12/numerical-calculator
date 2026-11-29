from roots.fixed_point import fixed_point_method

def g(x):
    return (4*x + 9) ** (1/3)

root, iterations = fixed_point_method(g, 2.5)

print("Approximate Root:", root)
print("Iterations:", iterations)
print("Function Value:", root**3 - 4*root - 9)