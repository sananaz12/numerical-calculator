from roots.newton_raphson import newton_raphson

def f(x):
    return x**3 - 4*x - 9

def df(x):
    return 3*x**2 - 4

root, iterations = newton_raphson(f, df, 2.5)

print("Approximate Root:", root)
print("Iterations:", iterations)
print("Function Value:", f(root))