
from pivoting.pivoting import partial_pivoting, complete_pivoting

A1 = [
    [0, 2, 1],
    [1, -2, -3],
    [2, 3, 1]
]

B1 = [7, -12, 11]

result1 = partial_pivoting(A1, B1)

print("Partial Pivoting Result:", result1)


A2 = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 10]
]

B2 = [14, 32, 53]

result2 = complete_pivoting(A2, B2)

print("Complete Pivoting Result:", result2)
