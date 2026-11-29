
def gauss_legendre_2point(f):
    
    x1 = -1 / (3 ** 0.5)
    x2 = 1 / (3 ** 0.5)

    w1 = 1
    w2 = 1

    result = w1 * f(x1) + w2 * f(x2)

    return result


def gauss_legendre_3point(f):

    x1 = -(3 / 5) ** 0.5
    x2 = 0
    x3 = (3 / 5) ** 0.5

    w1 = 5 / 9
    w2 = 8 / 9
    w3 = 5 / 9

    result = (w1 * f(x1) +
              w2 * f(x2) +
              w3 * f(x3))

    return result
