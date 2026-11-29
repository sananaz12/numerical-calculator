
from gram_schmidt.gram_schmidt import gram_schmidt

vectors = [
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1]
]

result = gram_schmidt(vectors)

print("Gram-Schmidt Orthogonalization")

print("\nOriginal Vectors:")
for v in vectors:
    print(v)

print("\nOrthogonal Vectors:")
for v in result:
    print(v)
