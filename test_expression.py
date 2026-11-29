from core.expression import create_function

equation = "x**3 - 4*x - 9"

function, expr = create_function(equation)

print("Equation:", expr)

print("f(0) =", function(0))
print("f(1) =", function(1))
print("f(2) =", function(2))
print("f(3) =", function(3))