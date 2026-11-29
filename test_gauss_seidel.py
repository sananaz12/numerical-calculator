
from gauss_seidel_iteration.gauss_seidel_iteration import gauss_seidel_iteration

A = [
    [4, 1, 1],
    [2, 5, 1],
    [1, 1, 3]
]

b = [6, 12, 10]

x = [0, 0, 0]

result = gauss_seidel_iteration(A, b, x, 10)

print("Gauss-Seidel Iteration")

print("\nSolution:")
for i in range(len(result)):
    print("x", i + 1, "=", result[i])
