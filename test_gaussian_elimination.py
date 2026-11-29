from gaussian_elimination.gaussian_elimination import gaussian_elimination

A = [
    [2, 1, -1],
    [-3, -1, 2],
    [-2, 1, 2]
]

B = [8, -11, -3]

result = gaussian_elimination(A, B)

print("Gaussian Elimination Result:", result)