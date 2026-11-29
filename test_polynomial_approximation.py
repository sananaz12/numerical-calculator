from polynomial_approximation.polynomial_approximation import polynomial_approximation

x_values = [1, 2, 3, 4, 5]
y_values = [2, 4, 6, 8, 10]

polynomial, coefficients = polynomial_approximation(x_values, y_values, 1)

print("Polynomial:", polynomial)
print("Coefficients:", coefficients)
print("Approximation at x=6:", polynomial(6))