from matrix_conditioning.matrix_conditioning import matrix_conditioning

A = [
    [1, 2],
    [3, 4]
]

result = matrix_conditioning(A)

print("Matrix Condition Number:", result)