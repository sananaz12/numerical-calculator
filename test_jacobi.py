
from jacobi_iteration.jacobi_iteration import jacobi_iteration

A = [
    [4, 1, 1],
    [2, 5, 1],
    [1, 1, 3]
]

b = [6, 12, 10]

x = [0, 0, 0]

result = jacobi_iteration(A, b, x, 10)

print("Jacobi Iteration")

print("\nSolution:")
for i in range(len(result)):
    print("x", i + 1, "=", result[i])
