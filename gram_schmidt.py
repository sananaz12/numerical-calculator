
def gram_schmidt(vectors):

    orthogonal = []

    for v in vectors:

        u = v.copy()

        for q in orthogonal:

            dot_product = 0
            norm = 0

            for i in range(len(v)):
                dot_product = dot_product + v[i] * q[i]
                norm = norm + q[i] * q[i]

            for i in range(len(v)):
                u[i] = u[i] - (dot_product / norm) * q[i]

        orthogonal.append(u)

    return orthogonal
