from runge_kutta.runge_kutta import runge_kutta

def function(x, y):
    return x + y

x0 = 0
y0 = 1
h = 0.1
n = 2

results = runge_kutta(function, x0, y0, h, n)

print("Runge-Kutta Results:")

for x, y in results:
    print("x =", x, "y =", y)