def midpoint_rule(function, a, b, n):
    h = (b - a) / n

    total = 0

    for i in range(n):
        midpoint = a + (i + 0.5) * h

        total = total + function(midpoint)

    result = h * total

    return result