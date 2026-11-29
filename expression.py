import sympy as sp

def create_function(expression):
    x = sp.Symbol('x')

    try:
        expr = sp.sympify(expression)

        function = sp.lambdify(
            x,
            expr,
            modules=["numpy"]
        )

        return function, expr

    except Exception as e:
        raise ValueError("Invalid mathematical expression!") from e


def evaluate_function(expression, value):
    function, expr = create_function(expression)

    try:
        result = function(value)

        if not sp.sympify(result).is_finite:
            raise ValueError("Result is not finite.")

        return result

    except Exception as e:
        raise ValueError("Unable to evaluate function.") from e