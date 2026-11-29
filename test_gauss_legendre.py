
from gauss_legendre.gauss_legendre import gauss_legendre_2point
from gauss_legendre.gauss_legendre import gauss_legendre_3point

def f(x):
    return x**4 + 2*x**2 + 1


result1 = gauss_legendre_2point(f)
result2 = gauss_legendre_3point(f)

print("Gauss-Legendre Quadrature")

print("2-Point Result:", result1)
print("3-Point Result:", result2)
