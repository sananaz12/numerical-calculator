import numpy as np

def curve_fitting(x_values, y_values):
    coefficients = np.polyfit(x_values, y_values, 1)

    fitted_values = np.polyval(coefficients, x_values)

    return coefficients, fitted_values