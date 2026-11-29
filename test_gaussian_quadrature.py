from gaussian_quadrature.gaussian_quadrature import gaussian_quadrature

def function(x):
    return x**2

a = 0
b = 2
n = 3

result = gaussian_quadrature(function, a, b, n)

print("Gaussian Quadrature Result:", result)