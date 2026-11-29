def validate_number(value):
    try:
        number = float(value)
        return number
    except ValueError:
        raise ValueError("Please enter a valid number!")


def validate_positive_integer(value):
    try:
        number = int(value)

        if number <= 0:
            raise ValueError("Number must be positive!")

        return number

    except ValueError:
        raise ValueError("Please enter a positive integer!")


def validate_interval(a, b):
    a = validate_number(a)
    b = validate_number(b)

    if a >= b:
        raise ValueError("First value must be smaller than second value!")

    return a, b