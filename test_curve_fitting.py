from curve_fitting.curve_fitting import curve_fitting

x_values = [1, 2, 3, 4, 5]
y_values = [2, 4, 5, 4, 5]

coefficients, fitted_values = curve_fitting(x_values, y_values)

print("Slope and Intercept:", coefficients)
print("Fitted Values:", fitted_values)