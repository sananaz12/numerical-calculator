def absolute_error(true_value, approximate_value):
    return abs(true_value - approximate_value)


def relative_error(true_value, approximate_value):
    if true_value == 0:
        return None

    return abs(true_value - approximate_value) / abs(true_value)


def percentage_error(true_value, approximate_value):
    error = relative_error(true_value, approximate_value)

    if error is None:
        return None

    return error * 100