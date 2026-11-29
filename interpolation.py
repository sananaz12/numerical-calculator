def linear_interpolation(x0, y0, x1, y1, x):
    if x1 == x0:
        print("Error: x0 and x1 cannot be equal")
        return None

    result = y0 + ((x - x0) * (y1 - y0)) / (x1 - x0)

    return result