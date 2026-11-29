from core.expression import create_function
from roots.bisection import bisection_method

equation = "x**3 - 4*x - 9"

function, expr = create_function(equation)

root, iterations = bisection_method(function, 2, 3)

print("Equation:", expr)
print("Approximate Root:", root)
print("Iterations:", iterations)
print("Function Value:", function(root))