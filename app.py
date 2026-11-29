import streamlit as st
import sys
import math
import re
import struct
from decimal import (
    Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP, localcontext
)
from pathlib import Path

import sympy as sp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# PROJECT PATH
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ==========================================================
# IMPORTS (unchanged)
# ==========================================================

from roots.bisection import bisection_method
from roots.fixed_point import fixed_point_method
from roots.newton_raphson import newton_raphson
from roots.secant import secant_method

from midpoint_rule.midpoint_rule import midpoint_rule
from trapezoidal_rule.trapezoidal_rule import trapezoidal_rule
from simpsons_rule.simpsons_rule import simpsons_rule
from simpsons_38_rule.simpsons_38_rule import simpsons_38_rule

from gauss_legendre.gauss_legendre import (
    gauss_legendre_2point,
    gauss_legendre_3point
)

from newton_forward.newton_forward import newton_forward
from newton_backward.newton_backward import newton_backward
from gauss_forward.gauss_forward import gauss_forward
from lagrange.lagrange import lagrange_interpolation
from spline_interpolation.spline_interpolation import spline_interpolation
from curve_fitting.curve_fitting import curve_fitting
from eigenvalues.eigenvalues import (
    characteristic_polynomial,
    eigen_decomposition
)


# ==========================================================
# PAGE CONFIGURATION & STYLE
# ==========================================================

st.set_page_config(
    page_title="Numerical Computing",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.main { background-color: #f5f7fb; }
h1, h2, h3 { color: #3d638a; }
.stButton > button {
    background-color: #243b55;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 8px 22px;
    font-weight: bold;
}
.stButton > button:hover {
    background-color: #3d638a;
    color: white;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #dce3ed;
}
.hero {
    background: linear-gradient(135deg, #243b55 0%, #3d638a 100%);
    padding: 22px 28px;
    border-radius: 14px;
    margin-bottom: 18px;
}
.hero h1, .hero p { color: white !important; margin: 0; }
.hero p { opacity: 0.85; margin-top: 6px; }
.card {
    background: white;
    border: 1px solid #dce3ed;
    border-left: 6px solid #3d638a;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.card h4 { margin: 0 0 4px 0; color: #243b55; }
div[data-testid="stMetric"] * { color: #243b55 !important; }
.card p { margin: 0; color: #55657a; font-size: 14px; }
</style>
""", unsafe_allow_html=True)


def page_header(title, subtitle=""):
    st.markdown(
        f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True
    )


# ==========================================================
# GENERAL HELPER FUNCTIONS
# ==========================================================

SAFE_NAMES = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "log10": lambda v: sp.log(v, 10),
    "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs,
    "pi": sp.pi, "e": sp.E, "E": sp.E
}


def parse_expression(text, variables):
    """Turn user text into a SymPy expression, allowing only known names."""
    text = text.strip()

    if not text:
        raise ValueError("Please enter a function.")

    # sympify evaluates Python code, so block everything that is not maths.
    if len(text) > 300 or not re.fullmatch(r"[A-Za-z0-9_+\-*/^()., ]+", text) \
            or "__" in text or re.search(r"[A-Za-z_)]\s*\.", text):
        raise ValueError("The function contains characters that are not allowed.")

    local = dict(SAFE_NAMES)
    local.update({name: sp.Symbol(name) for name in variables})

    unknown = sorted(set(re.findall(r"\b[A-Za-z_]\w*", text)) - set(local))

    if unknown:
        raise ValueError(
            f"Unknown name(s): {', '.join(unknown)}. "
            f"Allowed variables: {', '.join(variables)}."
        )

    try:
        return sp.sympify(text, locals=local)
    except Exception:
        raise ValueError(
            "Could not read the function. Write multiplication as 2*x."
        )


def make_function(variables, expr):
    """lambdify that also returns arrays of the right shape for constants."""
    raw = sp.lambdify(variables, expr, modules=["numpy"])

    def function(*args):
        value = raw(*args)
        shape = np.broadcast(*args).shape

        if np.shape(value) != shape:
            value = np.broadcast_to(value, shape)

        return np.asarray(value)[()]

    return function


def parse_function(expression):
    return make_function(
        [sp.Symbol("x")], parse_expression(expression, ["x"])
    )


def parse_ode_function(expression):
    return make_function(
        sp.symbols("x y"), parse_expression(expression, ["x", "y"])
    )


def parse_values(values):
    try:
        result = [float(v.strip()) for v in values.split(",")]

        if not result or not np.all(np.isfinite(result)):
            raise ValueError

        return result

    except Exception:
        raise ValueError("Enter valid finite numbers separated by commas.")


def parse_matrix(matrix_input):
    try:
        rows = [
            row for row in matrix_input.replace("\n", ";").split(";")
            if row.strip()
        ]

        if not rows or not matrix_input.strip():
            raise ValueError("Please enter a matrix.")

        try:
            matrix = [
                [float(value.strip()) for value in row.split(",")]
                for row in rows
            ]
        except ValueError:
            raise ValueError("Invalid matrix format. Example: 1,2; 3,4")

        columns = len(matrix[0])

        if columns == 0:
            raise ValueError("Matrix cannot be empty.")

        if any(len(row) != columns for row in matrix):
            raise ValueError("All matrix rows must have equal columns.")

        A = np.array(matrix, dtype=float)

        if not np.all(np.isfinite(A)):
            raise ValueError("Matrix values must be finite.")

        return A

    except ValueError:
        raise
    except Exception:
        raise ValueError("Invalid matrix format. Example: 1,2; 3,4")


def parse_vector(vector_input):
    return np.array(parse_values(vector_input), dtype=float)


def validate_square(A):
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square.")

    if A.shape[0] == 0:
        raise ValueError("Matrix cannot be empty.")


def validate_system(A, B):
    validate_square(A)

    if len(B) != A.shape[0]:
        raise ValueError("Matrix and vector dimensions do not match.")

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("Inputs must contain finite values.")


def is_singular(A):
    return np.linalg.matrix_rank(A) < A.shape[0]


def check_result(result):
    result = np.asarray(result, dtype=float)

    if not np.all(np.isfinite(result)):
        raise ValueError("Calculation produced non-finite values.")

    return result


def show_matrix(matrix, title):
    st.markdown(f"#### {title}")

    df = pd.DataFrame(np.asarray(matrix, dtype=float))

    st.dataframe(
        df.style.format("{:.6f}").background_gradient(cmap="Blues"),
        width="stretch"
    )


def show_matrix_graph(matrix, title):
    matrix = np.asarray(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(matrix, cmap="viridis", aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")

    fig.colorbar(image, ax=ax)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, f"{matrix[i, j]:.2f}",
                ha="center", va="center", color="white"
            )

    st.pyplot(fig)
    plt.close(fig)


# ---------- display-only helpers (do not change any method) ----------

def safe_eval(f, *args):
    return float(np.squeeze(f(*args)))


def show_table(df, precision=6):
    st.dataframe(
        df.style.format(precision=precision),
        width="stretch"
    )


def build_difference_table(y):
    table = [list(map(float, y))]

    for i in range(1, len(y)):
        previous = table[i - 1]
        table.append(
            [previous[j + 1] - previous[j] for j in range(len(previous) - 1)]
        )

    return table


# ==========================================================
# LINEAR ALGEBRA METHODS (unchanged)
# ==========================================================

def gaussian_elimination(A, B):
    A = np.array(A, dtype=float).copy()
    B = np.array(B, dtype=float).copy()

    validate_system(A, B)

    if is_singular(A):
        raise ValueError(
            "Matrix is singular: there is no unique solution."
        )

    n = len(B)

    for i in range(n):
        if abs(A[i, i]) < 1e-12:
            raise ValueError(
                "Zero pivot encountered. Use Partial Pivoting."
            )

        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            B[j] -= factor * B[i]

    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        if abs(A[i, i]) < 1e-12:
            raise ValueError("Matrix is singular.")

        x[i] = (
            B[i] - np.dot(A[i, i + 1:], x[i + 1:])
        ) / A[i, i]

    return check_result(x)


def partial_pivoting(A, B):
    A = np.array(A, dtype=float).copy()
    B = np.array(B, dtype=float).copy()

    validate_system(A, B)

    if is_singular(A):
        raise ValueError(
            "Matrix is singular: there is no unique solution."
        )

    n = len(B)

    for i in range(n):
        max_row = i + np.argmax(np.abs(A[i:, i]))

        A[[i, max_row]] = A[[max_row, i]]
        B[[i, max_row]] = B[[max_row, i]]

        if abs(A[i, i]) < 1e-12:
            raise ValueError("Matrix is singular.")

        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            B[j] -= factor * B[i]

    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (
            B[i] - np.dot(A[i, i + 1:], x[i + 1:])
        ) / A[i, i]

    return check_result(x)


def complete_pivoting(A, B):
    A = np.array(A, dtype=float).copy()
    B = np.array(B, dtype=float).copy()

    validate_system(A, B)

    if is_singular(A):
        raise ValueError(
            "Matrix is singular: there is no unique solution."
        )

    n = len(B)

    column_order = list(range(n))

    for i in range(n):
        sub_matrix = np.abs(A[i:, i:])
        position = np.unravel_index(
            np.argmax(sub_matrix), sub_matrix.shape
        )

        max_row = position[0] + i
        max_col = position[1] + i

        A[[i, max_row]] = A[[max_row, i]]
        B[[i, max_row]] = B[[max_row, i]]

        A[:, [i, max_col]] = A[:, [max_col, i]]

        column_order[i], column_order[max_col] = (
            column_order[max_col], column_order[i]
        )

        if abs(A[i, i]) < 1e-12:
            raise ValueError("Matrix is singular.")

        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            B[j] -= factor * B[i]

    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (
            B[i] - np.dot(A[i, i + 1:], x[i + 1:])
        ) / A[i, i]

    original_x = np.zeros(n)

    for i in range(n):
        original_x[column_order[i]] = x[i]

    return check_result(original_x)


def matrix_conditioning(A):
    if A.ndim != 2:
        raise ValueError("Enter a valid matrix.")

    return np.linalg.cond(A)


def lu_factorization(A):
    A = np.array(A, dtype=float)
    validate_square(A)

    n = len(A)
    L = np.eye(n)
    U = np.zeros((n, n))

    for i in range(n):
        for k in range(i, n):
            U[i, k] = A[i, k] - np.dot(L[i, :i], U[:i, k])

        # A zero in the very last pivot is fine: nothing is divided by it.
        if i < n - 1 and abs(U[i, i]) < 1e-12:
            raise ValueError(
                "LU factorization without pivoting is not possible "
                "for this matrix. Try a matrix with non-zero pivots."
            )

        for k in range(i + 1, n):
            L[k, i] = (
                A[k, i] - np.dot(L[k, :i], U[:i, i])
            ) / U[i, i]

    return L, U


def cholesky_factorization(A):
    A = np.array(A, dtype=float)
    validate_square(A)

    if not np.allclose(A, A.T, atol=1e-10):
        raise ValueError("Matrix must be symmetric.")

    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        raise ValueError("Matrix must be positive definite.")


def jacobi_iteration(A, b, x, iterations, tolerance=1e-8):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x, dtype=float).copy()

    validate_system(A, b)

    n = len(A)

    if len(x) != n:
        raise ValueError("Initial guess dimensions do not match.")

    if np.any(np.abs(np.diag(A)) < 1e-12):
        raise ValueError("Diagonal elements cannot be zero.")

    history = []
    converged = False

    for step in range(iterations):
        new_x = np.zeros(n)

        for i in range(n):
            total = np.dot(A[i, :], x) - A[i, i] * x[i]
            new_x[i] = (b[i] - total) / A[i, i]

        if not np.all(np.isfinite(new_x)):
            raise ValueError("Jacobi iteration diverged.")

        history.append(new_x.copy())

        error = np.linalg.norm(new_x - x)
        x = new_x

        if error < tolerance:
            converged = True
            break

    return x, history, converged


def gauss_seidel_iteration(A, b, x, iterations, tolerance=1e-8):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x, dtype=float).copy()

    validate_system(A, b)

    n = len(A)

    if len(x) != n:
        raise ValueError("Initial guess dimensions do not match.")

    if np.any(np.abs(np.diag(A)) < 1e-12):
        raise ValueError("Diagonal elements cannot be zero.")

    history = []
    converged = False

    for step in range(iterations):
        old_x = x.copy()

        for i in range(n):
            total = np.dot(A[i, :], x) - A[i, i] * x[i]
            x[i] = (b[i] - total) / A[i, i]

        if not np.all(np.isfinite(x)):
            raise ValueError("Gauss-Seidel iteration diverged.")

        history.append(x.copy())

        error = np.linalg.norm(x - old_x)

        if error < tolerance:
            converged = True
            break

    return x, history, converged


def matrix_inversion(A):
    A = np.array(A, dtype=float)
    validate_square(A)

    if is_singular(A):
        raise ValueError("Matrix is singular and cannot be inverted.")

    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        raise ValueError("Matrix is singular and cannot be inverted.")


# ==========================================================
# ORTHOGONALIZATION METHODS (unchanged)
# ==========================================================

def gram_schmidt(vectors):
    vectors = np.array(vectors, dtype=float)
    orthonormal = []

    for v in vectors:
        u = v.copy()

        for q in orthonormal:
            u -= np.dot(u, q) * q

        norm = np.linalg.norm(u)

        if norm < 1e-12:
            raise ValueError(
                "Input vectors must be linearly independent."
            )

        orthonormal.append(u / norm)

    return np.array(orthonormal)


def qr_factorization(A):
    A = np.array(A, dtype=float)

    if A.ndim != 2:
        raise ValueError("Enter a valid matrix.")

    m, n = A.shape

    if m < n:
        raise ValueError("Rows must be greater than or equal to columns.")

    if np.linalg.matrix_rank(A) < n:
        raise ValueError("Columns must be linearly independent.")

    # Modified Gram-Schmidt for better numerical stability.
    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    V = A.copy()

    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])

        if R[i, i] < 1e-12:
            raise ValueError("Matrix has dependent columns.")

        Q[:, i] = V[:, i] / R[i, i]

        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] -= R[i, j] * Q[:, i]

    return Q, R


def svd_decomposition(A):
    A = np.array(A, dtype=float)
    return np.linalg.svd(A, full_matrices=False)


# ==========================================================
# RUNGE KUTTA METHOD (unchanged)
# ==========================================================

def runge_kutta(function, x0, y0, h, n):
    if h == 0:
        raise ValueError("Step size cannot be zero.")

    x = float(x0)
    y = float(y0)
    results = []

    for i in range(n):
        k1 = h * function(x, y)
        k2 = h * function(x + h / 2, y + k1 / 2)
        k3 = h * function(x + h / 2, y + k2 / 2)
        k4 = h * function(x + h, y + k3)

        y += (k1 + 2*k2 + 2*k3 + k4) / 6
        x += h

        if not np.isfinite(y) or not np.isfinite(x):
            raise ValueError("Runge-Kutta produced a non-finite value.")

        results.append((x, y))

    return results


# ==========================================================
# GRADIENT DESCENT (unchanged)
# ==========================================================

def gradient_descent(
    gradient,
    initial_point,
    learning_rate,
    iterations,
    tolerance=0.000001
):
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    x = np.array(initial_point, dtype=float).copy()
    history = [x.copy()]
    converged = False

    for step in range(iterations):
        grad = np.asarray(gradient(x), dtype=float)

        if grad.shape != x.shape:
            raise ValueError("Gradient dimensions do not match.")

        if not np.all(np.isfinite(grad)):
            raise ValueError("Gradient contains invalid values.")

        if np.linalg.norm(grad) < tolerance:
            converged = True
            break

        new_x = x - learning_rate * grad

        if not np.all(np.isfinite(new_x)):
            raise ValueError(
                "Gradient Descent diverged. Try a smaller learning rate."
            )

        x = new_x
        history.append(x.copy())

    return x, history, converged


# ==========================================================
# STEP-BY-STEP TRACE HELPERS (display only)
# ==========================================================

# ---------- Root finding traces ----------

def bisection_trace(f, a, b, tol, max_iter):
    rows = []

    if safe_eval(f, a) == 0:
        b = a
    elif safe_eval(f, b) == 0:
        a = b

    for i in range(1, max_iter + 1):
        c = (a + b) / 2
        fa, fb, fc = safe_eval(f, a), safe_eval(f, b), safe_eval(f, c)

        rows.append({
            "Iteration": i, "a": a, "b": b, "c = (a+b)/2": c,
            "f(a)": fa, "f(b)": fb, "f(c)": fc,
            "Error |b−a|/2": abs(b - a) / 2
        })

        if abs(fc) < tol or abs(b - a) / 2 < tol:
            break

        if fa * fc < 0:
            b = c
        else:
            a = c

    return pd.DataFrame(rows)


def fixed_point_trace(g, x0, tol, max_iter):
    rows, x = [], x0

    for i in range(1, max_iter + 1):
        nx = safe_eval(g, x)
        err = abs(nx - x)

        rows.append({
            "Iteration": i, "xₙ": x, "xₙ₊₁ = g(xₙ)": nx,
            "Error |xₙ₊₁−xₙ|": err
        })

        x = nx

        if not np.isfinite(x) or err < tol:
            break

    return pd.DataFrame(rows)


def newton_trace(f, derivative, x0, tol, max_iter):
    rows, x = [], x0

    for i in range(1, max_iter + 1):
        fx, dfx = safe_eval(f, x), safe_eval(derivative, x)

        if dfx == 0 and fx != 0:
            break

        nx = x if fx == 0 else x - fx / dfx
        err = abs(nx - x)

        rows.append({
            "Iteration": i, "xₙ": x, "f(xₙ)": fx, "f'(xₙ)": dfx,
            "xₙ₊₁ = xₙ − f/f'": nx, "Error |xₙ₊₁−xₙ|": err
        })

        x = nx

        if err < tol or not np.isfinite(x):
            break

    return pd.DataFrame(rows)


def secant_trace(f, x0, x1, tol, max_iter):
    rows = []

    for i in range(1, max_iter + 1):
        f0, f1 = safe_eval(f, x0), safe_eval(f, x1)

        if f1 - f0 == 0:
            break

        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        err = abs(x2 - x1)

        rows.append({
            "Iteration": i, "xₙ₋₁": x0, "xₙ": x1, "f(xₙ₋₁)": f0,
            "f(xₙ)": f1, "xₙ₊₁": x2, "Error |xₙ₊₁−xₙ|": err
        })

        x0, x1 = x1, x2

        if err < tol or not np.isfinite(x1):
            break

    return pd.DataFrame(rows)


def render_root_output(result, df, f, formula, explanation, root_col,
                       err_col, tol, plot_range=None, fixed_point=False):
    if df.empty:
        raise ValueError("Could not generate iteration steps for this input.")

    tab1, tab2, tab3 = st.tabs(
        ["✅ Answer", "📝 Step-by-Step Solution", "📈 Graphs"]
    )

    last_x = float(df[root_col].iloc[-1])
    residual = safe_eval(f, last_x) - (last_x if fixed_point else 0)

    last_error = float(df[err_col].iloc[-1])
    converged = np.isfinite(last_x) and np.isfinite(residual) and (
        last_error < tol or abs(residual) < tol
    )

    with tab1:
        if converged:
            st.success(f"Result: {result}")
        else:
            st.warning(
                f"Result: {result}\n\nThe iteration did NOT converge to the "
                "selected tolerance. Try another initial guess, g(x) or more "
                "iterations."
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Approximate Root", f"{last_x:.8f}")
        c2.metric("Iterations Shown", len(df))
        c3.metric("g(x) − x" if fixed_point else "f(root)", f"{residual:.3e}")

    with tab2:
        st.markdown("#### Formula Used")
        st.latex(formula)
        st.markdown(explanation)

        st.markdown("#### Iteration Table")
        show_table(df, 8)
        st.caption(
            "The table is shown to explain every iteration. "
            "The final answer above comes from the method implementation."
        )

    with tab3:
        values = df[root_col].astype(float).values
        values = values[np.isfinite(values) & (np.abs(values) < 1e6)]

        if values.size == 0:
            st.info("The values diverged, so no graph can be drawn.")
            return

        if plot_range is None:
            lo, hi = values.min(), values.max()
            pad = max(1.0, (hi - lo) * 0.5)
            plot_range = (lo - pad, hi + pad)

        xs = np.linspace(plot_range[0], plot_range[1], 400)

        try:
            ys = np.array([safe_eval(f, v) for v in xs])
        except Exception:
            ys = np.full_like(xs, np.nan)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(xs, ys, label="g(x)" if fixed_point else "f(x)")

        if fixed_point:
            ax.plot(xs, xs, "--", label="y = x")
        else:
            ax.axhline(0, color="black", linewidth=0.8)

        ax.scatter(
            [last_x], [safe_eval(f, last_x)],
            color="red", zorder=5, label="Approximate root"
        )
        ax.set_title("Function Graph")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.semilogy(
            df["Iteration"],
            np.maximum(df[err_col].astype(float), 1e-18),
            marker="o"
        )
        ax.set_title("Error vs Iteration")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Error (log scale)")
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)


# ---------- Integration helpers ----------

def integration_nodes(method, a, b, n):
    h = (b - a) / n

    if method == "Midpoint Rule":
        xs = a + (np.arange(n) + 0.5) * h
        w = np.ones(n)
        factor = h
        formula = r"I \approx h \sum_{i=0}^{n-1} f\left(x_i + \frac{h}{2}\right)"

    elif method == "Trapezoidal Rule":
        xs = a + np.arange(n + 1) * h
        w = np.array([1] + [2] * (n - 1) + [1], dtype=float)
        factor = h / 2
        formula = r"I \approx \frac{h}{2}\left[f_0 + 2(f_1+\dots+f_{n-1}) + f_n\right]"

    elif method == "Simpson's 1/3 Rule":
        xs = a + np.arange(n + 1) * h
        w = np.array(
            [1 if i in (0, n) else (4 if i % 2 else 2) for i in range(n + 1)],
            dtype=float
        )
        factor = h / 3
        formula = r"I \approx \frac{h}{3}\left[f_0 + 4(f_1+f_3+\dots) + 2(f_2+f_4+\dots) + f_n\right]"

    else:
        xs = a + np.arange(n + 1) * h
        w = np.array(
            [1 if i in (0, n) else (2 if i % 3 == 0 else 3)
             for i in range(n + 1)],
            dtype=float
        )
        factor = 3 * h / 8
        formula = r"I \approx \frac{3h}{8}\left[f_0 + 3(f_1+f_2+f_4+\dots) + 2(f_3+f_6+\dots) + f_n\right]"

    return h, xs, w, factor, formula


def reference_integral(f, a, b, m=2000):
    xs = np.linspace(a, b, m + 1)
    ys = np.array([safe_eval(f, v) for v in xs])
    h = (b - a) / m

    return h / 3 * (
        ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-1:2].sum()
    )


# ---------- Interpolation helpers ----------

def lagrange_steps(xv, yv, t):
    rows, total = [], 0.0
    n = len(xv)

    for i in range(n):
        numerator = np.prod([t - xv[j] for j in range(n) if j != i])
        denominator = np.prod([xv[i] - xv[j] for j in range(n) if j != i])
        basis = numerator / denominator
        term = yv[i] * basis
        total += term

        rows.append({
            "i": i, "xᵢ": xv[i], "yᵢ": yv[i],
            "Numerator Π(x−xⱼ)": numerator,
            "Denominator Π(xᵢ−xⱼ)": denominator,
            "Lᵢ(x)": basis, "yᵢ·Lᵢ(x)": term
        })

    return pd.DataFrame(rows), total


def hermite_divided_differences(xv, yv, dyv):
    """Divided-difference table with every node repeated twice."""
    n = len(xv)
    z = np.zeros(2 * n)
    Q = np.full((2 * n, 2 * n), np.nan)

    for i in range(n):
        z[2 * i] = z[2 * i + 1] = xv[i]
        Q[2 * i, 0] = Q[2 * i + 1, 0] = yv[i]
        Q[2 * i + 1, 1] = dyv[i]

        if i != 0:
            Q[2 * i, 1] = (Q[2 * i, 0] - Q[2 * i - 1, 0]) / (z[2 * i] - z[2 * i - 1])

    for j in range(2, 2 * n):
        for i in range(j, 2 * n):
            Q[i, j] = (Q[i, j - 1] - Q[i - 1, j - 1]) / (z[i] - z[i - j])

    coefficients = np.array([Q[i, i] for i in range(2 * n)])

    return z, Q, coefficients


def hermite_value(z, coefficients, t):
    result, product = coefficients[0], 1.0

    for k in range(1, len(coefficients)):
        product *= (t - z[k - 1])
        result += coefficients[k] * product

    return float(result)


def hermite_terms(z, coefficients, t):
    rows, total, product = [], 0.0, 1.0

    for k in range(len(coefficients)):
        if k > 0:
            product *= (t - z[k - 1])

        term = coefficients[k] * product
        total += term

        rows.append({
            "k": k, "Coefficient f[z₀..zₖ]": coefficients[k],
            "Product Π(x − zᵢ)": product, "Term": term,
            "Running Sum": total
        })

    return pd.DataFrame(rows), total


def newton_steps(xv, yv, t, kind):
    table = build_difference_table(yv)
    h = xv[1] - xv[0]
    forward = kind == "forward"
    u = (t - xv[0]) / h if forward else (t - xv[-1]) / h

    rows, total, poly = [], 0.0, 1.0

    for k in range(len(yv)):
        if k > 0:
            poly *= (u - (k - 1)) if forward else (u + (k - 1))
            poly /= k

        diff = table[k][0] if forward else table[k][-1]
        term = diff * poly
        total += term

        rows.append({
            "k": k,
            "Δᵏy₀" if forward else "∇ᵏyₙ": diff,
            "u-polynomial / k!": poly,
            "Term": term,
            "Running Sum": total
        })

    return h, u, pd.DataFrame(rows)


def gauss_forward_steps(xv, yv, t):
    table = build_difference_table(yv)
    mid = (len(xv) - 1) // 2
    h = xv[1] - xv[0]
    u = (t - xv[mid]) / h
    rows, total, poly = [], 0.0, 1.0

    for k in range(len(yv)):
        index = mid - k // 2

        if not 0 <= index < len(table[k]):
            break

        if k > 0:
            # factors in order: u, (u-1), (u+1), (u-2), (u+2), ...
            offset = k // 2 if k % 2 == 0 else -(k // 2)
            poly *= (u - offset) / k

        term = table[k][index] * poly
        total += term
        rows.append({
            "k": k, "Central difference": table[k][index],
            "u-polynomial / k!": poly, "Term": term, "Running Sum": total
        })

    return h, u, mid, pd.DataFrame(rows)


def decimal_cut(number, places, rounding):
    """Round/truncate the decimal digits the user sees (0.29 stays 0.29)."""
    with localcontext() as context:
        context.prec = 400
        step = Decimal(1).scaleb(-places)
        return float(Decimal(str(number)).quantize(step, rounding=rounding))


# ---------- Linear algebra traces ----------

def elimination_trace(A, B, mode="none"):
    A = np.array(A, dtype=float).copy()
    B = np.array(B, dtype=float).copy()
    n = len(B)
    order = list(range(n))
    steps = []

    def snap(title):
        columns = [f"x{order[k] + 1}" for k in range(n)] + ["B"]
        df = pd.DataFrame(
            np.column_stack([A, B]),
            columns=columns,
            index=[f"R{i + 1}" for i in range(n)]
        )
        steps.append((title, df))

    snap("Write the augmented matrix [A | B]")

    for i in range(n):
        if mode == "partial":
            max_row = i + int(np.argmax(np.abs(A[i:, i])))

            if max_row != i:
                A[[i, max_row]] = A[[max_row, i]]
                B[[i, max_row]] = B[[max_row, i]]
                snap(
                    f"Partial pivoting: swap R{i + 1} ↔ R{max_row + 1} "
                    f"(largest pivot = {abs(A[i, i]):.4f})"
                )

        elif mode == "complete":
            sub = np.abs(A[i:, i:])
            r, c = np.unravel_index(np.argmax(sub), sub.shape)
            r, c = r + i, c + i

            if r != i or c != i:
                A[[i, r]] = A[[r, i]]
                B[[i, r]] = B[[r, i]]
                A[:, [i, c]] = A[:, [c, i]]
                order[i], order[c] = order[c], order[i]
                snap(
                    f"Complete pivoting: swap rows R{i + 1} ↔ R{r + 1} and "
                    f"columns {i + 1} ↔ {c + 1} (pivot = {abs(A[i, i]):.4f})"
                )

        if abs(A[i, i]) < 1e-12:
            break

        for j in range(i + 1, n):
            if A[j, i] == 0:
                continue

            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            B[j] -= factor * B[i]
            A[j, i] = 0.0
            snap(f"R{j + 1} → R{j + 1} − ({factor:.4f}) × R{i + 1}")

    back, x = [], np.zeros(n)

    for i in range(n - 1, -1, -1):
        if abs(A[i, i]) < 1e-12:
            back.append("Zero pivot found — the system is singular.")
            break

        s = np.dot(A[i, i + 1:], x[i + 1:])
        x[i] = (B[i] - s) / A[i, i]
        back.append(
            f"x{order[i] + 1} = ({B[i]:.4f} − {s:.4f}) / {A[i, i]:.4f} "
            f"= **{x[i]:.6f}**"
        )

    return steps, back


def render_elimination(A, B, mode):
    steps, back = elimination_trace(A, B, mode)

    for k, (title, df) in enumerate(steps):
        st.markdown(f"**Step {k + 1}:** {title}")
        st.dataframe(df.style.format(precision=4), width="stretch")

    st.markdown("**Final Step: Back Substitution**")

    for line in back:
        st.markdown(f"- {line}")


def inverse_trace(A):
    A = np.array(A, dtype=float)
    n = len(A)
    M = np.column_stack([A, np.eye(n)])
    columns = [f"A{j + 1}" for j in range(n)] + [f"I{j + 1}" for j in range(n)]
    steps = []

    def snap(title):
        steps.append((
            title,
            pd.DataFrame(
                M.copy(), columns=columns,
                index=[f"R{i + 1}" for i in range(n)]
            )
        ))

    snap("Write the augmented matrix [A | I]")

    for i in range(n):
        p = i + int(np.argmax(np.abs(M[i:, i])))

        if p != i:
            M[[i, p]] = M[[p, i]]
            snap(f"Swap R{i + 1} ↔ R{p + 1}")

        pivot = M[i, i]
        M[i] = M[i] / pivot
        snap(f"R{i + 1} → R{i + 1} / ({pivot:.4f})")

        for j in range(n):
            if j != i and M[j, i] != 0:
                factor = M[j, i]
                M[j] = M[j] - factor * M[i]
                M[j, i] = 0.0
                snap(f"R{j + 1} → R{j + 1} − ({factor:.4f}) × R{i + 1}")

    return steps


def first_iteration_lines(A, b, x0, gauss_seidel):
    n = len(b)
    x = np.array(x0, dtype=float).copy()
    new = x.copy()
    lines = []

    for i in range(n):
        source = new if gauss_seidel else x
        total = np.dot(A[i, :], source) - A[i, i] * source[i]
        new[i] = (b[i] - total) / A[i, i]
        lines.append(
            f"x{i + 1}⁽¹⁾ = ({b[i]:.4f} − {total:.4f}) / {A[i, i]:.4f} "
            f"= **{new[i]:.6f}**"
        )

    return lines


# ---------- Orthogonalization traces ----------

def gram_schmidt_steps(vectors):
    Q, output = [], []

    for k, v in enumerate(vectors, 1):
        u = v.copy()
        lines = [f"Start with v{k} = {np.round(v, 4)}"]

        for j, q in enumerate(Q, 1):
            c = np.dot(u, q)
            u = u - c * q
            lines.append(
                f"Remove component along q{j}: (u·q{j}) = {c:.4f}, "
                f"u = {np.round(u, 4)}"
            )

        norm = np.linalg.norm(u)
        lines.append(f"Length ‖u‖ = {norm:.6f}")

        q_new = u / norm
        lines.append(f"q{k} = u / ‖u‖ = {np.round(q_new, 6)}")

        Q.append(q_new)
        output.append((f"Vector {k}", lines))

    return output


# ---------- Eigenvalue pages ----------

def format_number(z):
    z = complex(z)
    real = 0.0 if abs(z.real) < 1e-10 else z.real

    if abs(z.imag) < 1e-10:
        return f"{real:.6f}"

    return f"{real:.6f} {'+' if z.imag > 0 else '-'} {abs(z.imag):.6f}i"


def render_eigen(A):
    values, vectors = eigen_decomposition(A)
    coefficients = characteristic_polynomial(A)
    n = len(values)
    names = [f"λ{i + 1}" for i in range(n)]

    tab1, tab2, tab3 = st.tabs(
        ["✅ Answer", "📝 Step-by-Step Solution", "📈 Graph"]
    )

    with tab1:
        st.markdown("#### Eigenvalues")
        show_vectors = pd.DataFrame(
            [[format_number(v) for v in row] for row in vectors],
            columns=[f"v{i + 1}" for i in range(n)],
            index=[f"component {i + 1}" for i in range(n)]
        )
        st.dataframe(pd.DataFrame({
            "Name": names,
            "Eigenvalue": [format_number(v) for v in values],
            "Magnitude |λ|": np.abs(values)
        }), width="stretch", hide_index=True)

        st.markdown("#### Eigenvectors (column vᵢ belongs to λᵢ, unit length)")
        st.dataframe(show_vectors, width="stretch")

        if np.linalg.matrix_rank(vectors, tol=1e-6) < n:
            st.warning(
                "This matrix appears to be defective (or nearly so): it does "
                "not have a full set of independent eigenvectors."
            )

    with tab2:
        st.markdown("**Step 1:** Solve the characteristic equation")
        st.latex(r"\det(\lambda I - A) = 0")
        terms = [
            f"({c:.6g})" + (rf"\lambda^{{{n - k}}}" if n - k else "")
            for k, c in enumerate(coefficients)
        ]
        st.latex(" + ".join(terms) + " = 0")

        st.markdown("**Step 2:** Roots of this polynomial are the eigenvalues")
        st.markdown(", ".join(
            f"{name} = **{format_number(v)}**" for name, v in zip(names, values)
        ))

        st.markdown("**Step 3:** For each λ solve (A − λI)v = 0 and normalize v")

        st.markdown("**Step 4:** Verify A·v = λ·v")
        st.dataframe(pd.DataFrame({
            "Eigenpair": names,
            "‖Av − λv‖": [
                np.linalg.norm(A @ vectors[:, i] - values[i] * vectors[:, i])
                for i in range(n)
            ]
        }).style.format({"‖Av − λv‖": "{:.3e}"}),
            width="stretch", hide_index=True)

        st.markdown(
            f"**Checks:** Σλ = {format_number(np.sum(values))} "
            f"(trace = {np.trace(A):.6f}),  Πλ = {format_number(np.prod(values))} "
            f"(det = {np.linalg.det(A):.6f})"
        )

    with tab3:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(values.real, values.imag, s=70, color="red")

        for name, v in zip(names, values):
            ax.annotate(name, (v.real, v.imag), xytext=(5, 5),
                        textcoords="offset points")

        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_title("Eigenvalues in the Complex Plane")
        ax.set_xlabel("Real part")
        ax.set_ylabel("Imaginary part")
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("📊 Numerical Computing")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Method",
    [
        "Home",
        "Root Finding",
        "Numerical Integration",
        "Interpolation",
        "Linear Algebra",
        "Differentiation, ODEs & Optimization",
        "Numerical Errors"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Every method shows the answer, step-by-step solution, "
    "tables and graphs."
)


# ==========================================================
# HOME
# ==========================================================

if page == "Home":
    page_header(
        "📊 Numerical Computing Calculator",
        "Solve numerical methods with full step-by-step working, tables and graphs"
    )

    st.markdown("### Available Categories")

    col1, col2 = st.columns(2)

    cards = [
        ("🔍 Root Finding",
         "Bisection, Fixed Point, Newton-Raphson, Secant"),
        ("∫ Numerical Integration",
         "Midpoint, Trapezoidal, Simpson's 1/3 & 3/8, Gaussian Quadrature"),
        ("📈 Interpolation",
         "Newton Forward/Backward, Gauss Forward, Lagrange, Hermite, Spline, Curve Fitting"),
        ("🧮 Linear Algebra",
         "Elimination, Pivoting, LU, Cholesky, Jacobi, Gauss-Seidel, Inverse, Eigenvalues"),
        ("⚙️ Differentiation, ODEs & Optimization",
         "Runge-Kutta, Gram-Schmidt, QR, SVD, Gradient Descent"),
        ("⚠️ Numerical Errors",
         "Absolute, Relative, Round-off, Truncation, IEEE 754, Cancellation"),
    ]

    for index, (title, text) in enumerate(cards):
        target = col1 if index % 2 == 0 else col2
        target.markdown(
            f"<div class='card'><h4>{title}</h4><p>{text}</p></div>",
            unsafe_allow_html=True
        )

    st.markdown("### How to use")
    st.markdown("""
    1. Select a category from the sidebar.
    2. Choose a method and enter your values.
    3. Press **Calculate** to see the **Answer**, the **Step-by-Step Solution**,
       and the **Graphs**.
    """)


# ==========================================================
# ROOT FINDING
# ==========================================================

elif page == "Root Finding":
    page_header(
        "🔍 Root Finding Methods",
        "Find x such that f(x) = 0 with every iteration explained"
    )

    method = st.selectbox(
        "Select Root Finding Method",
        [
            "Bisection Method",
            "Fixed Point Method",
            "Newton Raphson Method",
            "Secant Method"
        ]
    )

    function_input = "x**2 - 4"

    if method != "Fixed Point Method":
        function_input = st.text_input("Enter Function f(x)", function_input)

    tolerance = st.number_input(
        "Tolerance", min_value=0.000000001,
        value=0.0001, format="%.9f"
    )

    max_iterations = st.number_input(
        "Maximum Iterations", min_value=1, value=100
    )

    if method == "Bisection Method":
        a = st.number_input("Lower limit (a)", value=1.0, format="%.6f")
        b = st.number_input("Upper limit (b)", value=3.0, format="%.6f")

        if st.button("Calculate"):
            try:
                if a >= b:
                    raise ValueError("Lower limit must be smaller than upper limit.")

                f = parse_function(function_input)

                fa, fb = safe_eval(f, a), safe_eval(f, b)

                if not (np.isfinite(fa) and np.isfinite(fb)):
                    raise ValueError("f(x) is not defined at an endpoint.")

                if fa * fb > 0:
                    raise ValueError(
                        "Bisection requires opposite signs at the endpoints."
                    )

                result = bisection_method(
                    f, a, b, tolerance, int(max_iterations)
                )

                df = bisection_trace(f, a, b, tolerance, int(max_iterations))

                render_root_output(
                    result, df, f,
                    r"c_n = \frac{a_n + b_n}{2}",
                    "**Idea:** If f(a) and f(b) have opposite signs, a root lies "
                    "between them.\n\n"
                    "1. Find the midpoint c = (a + b) / 2.\n"
                    "2. If f(a)·f(c) < 0 the root is in [a, c], so set b = c; "
                    "otherwise set a = c.\n"
                    "3. Repeat until |f(c)| or |b − a|/2 is below the tolerance.",
                    "c = (a+b)/2", "Error |b−a|/2",
                    tolerance,
                    plot_range=(a, b)
                )

            except Exception as e:
                st.error(str(e))

    elif method == "Fixed Point Method":
        g_input = st.text_input("Enter g(x)", "2/x")
        initial_guess = st.number_input("Initial Guess", value=1.5, format="%.6f")

        if st.button("Calculate"):
            try:
                g = parse_function(g_input)

                result = fixed_point_method(
                    g, initial_guess, tolerance, int(max_iterations)
                )

                df = fixed_point_trace(
                    g, initial_guess, tolerance, int(max_iterations)
                )

                render_root_output(
                    result, df, g,
                    r"x_{n+1} = g(x_n)",
                    "**Idea:** Rewrite f(x) = 0 as x = g(x) and repeatedly apply "
                    "g starting from the initial guess.\n\n"
                    "The method converges when |g'(x)| < 1 near the root. "
                    "The graph shows where y = g(x) meets y = x.",
                    "xₙ₊₁ = g(xₙ)", "Error |xₙ₊₁−xₙ|",
                    tolerance,
                    fixed_point=True
                )

            except Exception as e:
                st.error(str(e))

    elif method == "Newton Raphson Method":
        initial_guess = st.number_input("Initial Guess", value=1.5, format="%.6f")

        if st.button("Calculate"):
            try:
                x = sp.symbols("x")
                expr = parse_expression(function_input, ["x"])

                f = make_function([x], expr)
                derivative = make_function([x], sp.diff(expr, x))

                result = newton_raphson(
                    f, derivative, initial_guess,
                    tolerance, int(max_iterations)
                )

                df = newton_trace(
                    f, derivative, initial_guess,
                    tolerance, int(max_iterations)
                )

                if df.empty:
                    raise ValueError("Derivative is zero at the starting point.")

                st.info(f"f(x) = {expr}     |     f'(x) = {sp.diff(expr, x)}")

                render_root_output(
                    result, df, f,
                    r"x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}",
                    "**Idea:** Draw the tangent line at xₙ; where it crosses the "
                    "x-axis is the next, better guess xₙ₊₁.\n\n"
                    "The derivative f'(x) is calculated automatically.",
                    "xₙ₊₁ = xₙ − f/f'", "Error |xₙ₊₁−xₙ|",
                    tolerance
                )

            except Exception as e:
                st.error(str(e))

    elif method == "Secant Method":
        x0 = st.number_input("First Initial Guess", value=1.0, format="%.6f")
        x1 = st.number_input("Second Initial Guess", value=3.0, format="%.6f")

        if st.button("Calculate"):
            try:
                f = parse_function(function_input)

                result = secant_method(
                    f, x0, x1, tolerance, int(max_iterations)
                )

                df = secant_trace(f, x0, x1, tolerance, int(max_iterations))

                render_root_output(
                    result, df, f,
                    r"x_{n+1} = x_n - f(x_n)\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}",
                    "**Idea:** Like Newton's method, but the derivative is "
                    "replaced by the slope of the line through the last two points.",
                    "xₙ₊₁", "Error |xₙ₊₁−xₙ|",
                    tolerance
                )

            except Exception as e:
                st.error(str(e))


# ==========================================================
# NUMERICAL INTEGRATION
# ==========================================================

elif page == "Numerical Integration":
    page_header(
        "∫ Numerical Integration",
        "Approximate definite integrals with a full working table and graph"
    )

    method = st.selectbox(
        "Select Integration Method",
        [
            "Midpoint Rule",
            "Trapezoidal Rule",
            "Simpson's 1/3 Rule",
            "Simpson's 3/8 Rule",
            "Gaussian Quadrature"
        ]
    )

    function_input = st.text_input("Enter Function f(x)", "x**2")

    if method == "Gaussian Quadrature":
        st.info("Gaussian Quadrature is implemented on the fixed interval [-1, 1].")

        points = st.selectbox("Select Number of Points", ["2 Point", "3 Point"])

        if st.button("Calculate"):
            try:
                f = parse_function(function_input)

                result = (
                    gauss_legendre_2point(f)
                    if points == "2 Point"
                    else gauss_legendre_3point(f)
                )

                if points == "2 Point":
                    nodes = np.array([-1 / math.sqrt(3), 1 / math.sqrt(3)])
                    weights = np.array([1.0, 1.0])
                else:
                    nodes = np.array([-math.sqrt(3 / 5), 0.0, math.sqrt(3 / 5)])
                    weights = np.array([5 / 9, 8 / 9, 5 / 9])

                values = np.array([safe_eval(f, v) for v in nodes])

                tab1, tab2, tab3 = st.tabs(
                    ["✅ Answer", "📝 Step-by-Step Solution", "📈 Graph"]
                )

                with tab1:
                    st.success(f"Integral Result: {result}")
                    c1, c2 = st.columns(2)
                    c1.metric("Method", f"Gauss-Legendre {points}")
                    c2.metric("Sum of wᵢ·f(xᵢ)", f"{np.sum(weights * values):.8f}")

                with tab2:
                    st.markdown("#### Formula Used")
                    st.latex(r"\int_{-1}^{1} f(x)\,dx \approx \sum_{i} w_i\, f(x_i)")
                    st.markdown(
                        "Nodes xᵢ and weights wᵢ are fixed numbers for this rule."
                    )
                    show_table(pd.DataFrame({
                        "i": range(1, len(nodes) + 1),
                        "Node xᵢ": nodes,
                        "Weight wᵢ": weights,
                        "f(xᵢ)": values,
                        "wᵢ·f(xᵢ)": weights * values
                    }), 8)
                    st.markdown(
                        "**Final sum:** "
                        + " + ".join(f"{w:.4f}×{v:.4f}" for w, v in zip(weights, values))
                        + f" = **{np.sum(weights * values):.8f}**"
                    )

                with tab3:
                    gx = np.linspace(-1, 1, 300)
                    gy = [safe_eval(f, v) for v in gx]
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(gx, gy, label="f(x)")
                    ax.fill_between(gx, gy, alpha=0.2)
                    ax.scatter(nodes, values, color="red", zorder=5, label="Gauss nodes")
                    ax.set_title("Gaussian Quadrature on [-1, 1]")
                    ax.grid(True)
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)

            except Exception as e:
                st.error(str(e))

    else:
        a = st.number_input("Lower Limit (a)", value=0.0, format="%.6f")
        b = st.number_input("Upper Limit (b)", value=1.0, format="%.6f")

        n = st.number_input(
            "Number of Subintervals",
            min_value=1,
            value=6 if method == "Simpson's 3/8 Rule" else 4, step=1
        )

        if st.button("Calculate"):
            try:
                if a == b:
                    raise ValueError("Upper and lower limits cannot be equal.")

                if method == "Simpson's 1/3 Rule" and int(n) % 2 != 0:
                    raise ValueError(
                        "Simpson's 1/3 Rule requires an even number of subintervals."
                    )

                if method == "Simpson's 3/8 Rule" and int(n) % 3 != 0:
                    raise ValueError(
                        "Simpson's 3/8 Rule requires the number of subintervals "
                        "to be a multiple of 3."
                    )

                f = parse_function(function_input)

                if method == "Midpoint Rule":
                    result = midpoint_rule(f, a, b, int(n))

                elif method == "Trapezoidal Rule":
                    result = trapezoidal_rule(f, a, b, int(n))

                elif method == "Simpson's 1/3 Rule":
                    result = simpsons_rule(f, a, b, int(n))

                else:
                    result = simpsons_38_rule(f, a, b, int(n))

                if not np.isfinite(result):
                    raise ValueError("Result is not finite.")

                h, xs, w, factor, formula = integration_nodes(
                    method, a, b, int(n)
                )
                fx = np.array([safe_eval(f, v) for v in xs])
                weighted = w * fx
                total = weighted.sum()
                steps_value = factor * total
                reference = reference_integral(f, a, b)

                if not np.isfinite(reference):
                    st.warning(
                        "A reference value could not be computed (f may be "
                        "undefined somewhere in the interval)."
                    )

                tab1, tab2, tab3 = st.tabs(
                    ["✅ Answer", "📝 Step-by-Step Solution", "📈 Graph"]
                )

                with tab1:
                    st.success(f"Integral Result: {result}")

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Step Size h", f"{h:.6f}")
                    c2.metric("Reference Value", f"{reference:.8f}")
                    c3.metric("Absolute Error", f"{abs(float(result) - reference):.3e}")
                    st.caption(
                        "Reference value is a high-accuracy numerical estimate "
                        "(Simpson with 2000 subintervals) used only for comparison."
                    )

                with tab2:
                    st.markdown("#### Step 1: Formula")
                    st.latex(formula)

                    st.markdown("#### Step 2: Step size")
                    st.latex(
                        rf"h = \frac{{b-a}}{{n}} = \frac{{{b} - ({a})}}{{{int(n)}}} = {h:.6f}"
                    )

                    st.markdown("#### Step 3: Table of nodes")
                    show_table(pd.DataFrame({
                        "i": range(len(xs)),
                        "xᵢ": xs,
                        "f(xᵢ)": fx,
                        "Weight": w,
                        "Weight × f(xᵢ)": weighted
                    }), 8)

                    st.markdown("#### Step 4: Substitute")
                    st.markdown(
                        f"Σ (weight × f) = **{total:.8f}**, multiplier = **{factor:.8f}**"
                    )
                    st.markdown(
                        f"**I ≈ {factor:.8f} × {total:.8f} = {steps_value:.8f}**"
                    )

                with tab3:
                    gx = np.linspace(min(a, b), max(a, b), 400)
                    gy = [safe_eval(f, v) for v in gx]

                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(gx, gy, label="f(x)", color="black")

                    if method == "Midpoint Rule":
                        ax.bar(
                            xs, fx, width=abs(h), alpha=0.3,
                            edgecolor="blue", label="Midpoint rectangles"
                        )
                    elif method == "Trapezoidal Rule":
                        ax.fill_between(xs, fx, alpha=0.3, label="Trapezoids")
                        ax.plot(xs, fx, "o--", color="blue")
                    else:
                        ax.fill_between(gx, gy, alpha=0.25, label="Area")
                        ax.scatter(xs, fx, color="red", zorder=5, label="Nodes")

                    ax.axhline(0, color="gray", linewidth=0.8)
                    ax.set_title(f"{method} (n = {int(n)})")
                    ax.set_xlabel("x")
                    ax.set_ylabel("f(x)")
                    ax.grid(True)
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)

            except Exception as e:
                st.error(str(e))


# ==========================================================
# INTERPOLATION
# ==========================================================

elif page == "Interpolation":
    page_header(
        "📈 Interpolation Methods",
        "Estimate values between data points and fit curves"
    )

    method = st.selectbox(
        "Select Interpolation Method",
        [
            "Newton Forward",
            "Newton Backward",
            "Gauss Forward",
            "Lagrange Interpolation",
            "Hermite Interpolation",
            "Spline Interpolation",
            "Curve Fitting"
        ]
    )

    st.markdown("### Enter Data Points")

    x_input = st.text_input("Enter X Values", "1, 2, 3, 4")
    y_input = st.text_input("Enter Y Values", "1, 8, 27, 64")

    if method == "Hermite Interpolation":
        dy_input = st.text_input(
            "Enter Derivative Values f'(x) at each X", "3, 12, 27, 48"
        )

    if method != "Curve Fitting":
        target_x = st.number_input("Enter value of x", value=1.5, format="%.6f")

    if st.button("Calculate"):
        try:
            x_values = np.array(parse_values(x_input), dtype=float)
            y_values = np.array(parse_values(y_input), dtype=float)

            if len(x_values) != len(y_values):
                raise ValueError("X and Y values must have equal lengths.")

            if len(x_values) < 2:
                raise ValueError("At least two data points are required.")

            if len(np.unique(x_values)) != len(x_values):
                raise ValueError("X values must be unique.")

            if method == "Hermite Interpolation":
                dy_values = np.array(parse_values(dy_input), dtype=float)

                if len(dy_values) != len(x_values):
                    raise ValueError(
                        "Derivative values must have the same count as X values."
                    )

            st.subheader("Input Data")

            input_data = {"X Values": x_values, "Y Values": y_values}

            if method == "Hermite Interpolation":
                input_data["f'(x) Values"] = dy_values

            st.dataframe(
                pd.DataFrame(input_data),
                width="stretch"
            )

            if method == "Curve Fitting":
                coefficients, fitted_values = curve_fitting(
                    x_values, y_values
                )

                # Calculate the line coefficients directly so the
                # GUI does not depend on the returned coefficient order.
                slope, intercept = np.polyfit(
                    x_values, y_values, 1
                )

                fitted_values = np.asarray(fitted_values, dtype=float)

                if len(fitted_values) != len(y_values):
                    raise ValueError(
                        "Curve fitting must return one fitted value per data point."
                    )

                st.subheader("Curve Fitting Result")

                st.success(
                    f"Best Fit Line: y = {slope:.6f}x + {intercept:.6f}"
                )

                st.write(f"**Slope:** {slope:.8f}")
                st.write(f"**Intercept:** {intercept:.8f}")

                residuals = y_values - fitted_values
                ss_res = np.sum(residuals ** 2)
                ss_tot = np.sum((y_values - np.mean(y_values)) ** 2)

                r_squared = (
                    1.0 if ss_res == 0 else 0.0
                ) if ss_tot == 0 else 1 - ss_res / ss_tot

                st.write(f"**R-squared:** {r_squared:.6f}")

                with st.expander("📝 Step-by-Step Solution (Least Squares)", expanded=True):
                    npts = len(x_values)
                    sx, sy = x_values.sum(), y_values.sum()
                    sxy = (x_values * y_values).sum()
                    sxx = (x_values ** 2).sum()

                    st.markdown("**Step 1: Fit the line** y = mx + c")
                    st.markdown("**Step 2: Build the sums table**")
                    sums_df = pd.DataFrame({
                        "x": x_values, "y": y_values,
                        "x·y": x_values * y_values, "x²": x_values ** 2
                    })
                    sums_df.index = sums_df.index.astype(str)
                    sums_df.loc["Σ"] = [sx, sy, sxy, sxx]
                    show_table(sums_df, 6)

                    st.markdown("**Step 3: Formulas**")
                    st.latex(r"m = \frac{n\sum xy - \sum x \sum y}{n\sum x^2 - (\sum x)^2}")
                    st.latex(r"c = \frac{\sum y - m\sum x}{n}")

                    st.markdown("**Step 4: Substitute**")
                    st.latex(
                        rf"m = \frac{{{npts}({sxy:.4f}) - ({sx:.4f})({sy:.4f})}}"
                        rf"{{{npts}({sxx:.4f}) - ({sx:.4f})^2}} = {slope:.6f}"
                    )
                    st.latex(
                        rf"c = \frac{{{sy:.4f} - ({slope:.6f})({sx:.4f})}}{{{npts}}} = {intercept:.6f}"
                    )
                    st.success(f"y = {slope:.6f}x + {intercept:.6f}")

                st.dataframe(
                    pd.DataFrame({
                        "X": x_values,
                        "Actual Y": y_values,
                        "Fitted Y": fitted_values,
                        "Residuals": residuals
                    }),
                    width="stretch"
                )

                fig, ax = plt.subplots()

                indices = np.argsort(x_values)

                ax.scatter(x_values, y_values, label="Original Data")
                ax.plot(
                    x_values[indices],
                    fitted_values[indices],
                    label="Best Fit Line"
                )

                ax.set_title("Linear Curve Fitting")
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.grid(True)
                ax.legend()

                st.pyplot(fig)
                plt.close(fig)

            else:
                if method in [
                    "Newton Forward", "Newton Backward", "Gauss Forward"
                ]:
                    differences = np.diff(x_values)

                    if not np.allclose(differences, differences[0]):
                        raise ValueError(
                            "This method requires equally spaced X values."
                        )

                if method in [
                    "Newton Forward", "Newton Backward",
                    "Gauss Forward", "Spline Interpolation"
                ]:
                    if not np.all(np.diff(x_values) > 0):
                        raise ValueError(
                            "Please enter X values in ascending order."
                        )

                if method == "Newton Forward":
                    result = newton_forward(
                        x_values.tolist(), y_values.tolist(), target_x
                    )

                elif method == "Newton Backward":
                    result = newton_backward(
                        x_values.tolist(), y_values.tolist(), target_x
                    )

                elif method == "Gauss Forward":
                    result = gauss_forward(
                        x_values.tolist(), y_values.tolist(), target_x
                    )

                elif method == "Lagrange Interpolation":
                    result = lagrange_interpolation(
                        x_values.tolist(), y_values.tolist(), target_x
                    )

                elif method == "Hermite Interpolation":
                    hz, hQ, hcoef = hermite_divided_differences(
                        x_values, y_values, dy_values
                    )
                    result = hermite_value(hz, hcoef, target_x)

                else:
                    result = spline_interpolation(
                        x_values.tolist(), y_values.tolist(), target_x
                    )

                if not np.isfinite(result):
                    raise ValueError("Interpolation produced a non-finite result.")

                st.subheader("Interpolation Result")

                if not min(x_values) <= target_x <= max(x_values):
                    st.warning(
                        "x is outside the data range (extrapolation), so the "
                        "result may be inaccurate."
                    )
                st.success(
                    f"Interpolated value at x = {target_x} is {result}"
                )

                xl, yl = x_values.tolist(), y_values.tolist()

                if method in [
                    "Newton Forward", "Newton Backward", "Gauss Forward"
                ]:
                    difference_table = build_difference_table(y_values)

                    table_data = {}

                    for i, row in enumerate(difference_table):
                        table_data[f"Difference {i}"] = (
                            row + [None] * (len(y_values) - len(row))
                        )

                    table_title = (
                        "Backward Difference Table"
                        if method == "Newton Backward"
                        else "Forward Difference Table"
                    )

                    st.subheader(table_title)

                    st.dataframe(
                        pd.DataFrame(table_data),
                        width="stretch"
                    )

                # ---------- Step-by-step solution ----------
                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    if method == "Newton Forward":
                        h, u, steps_df = newton_steps(xl, yl, target_x, "forward")
                        st.latex(
                            r"f(x) = y_0 + u\Delta y_0 + \frac{u(u-1)}{2!}\Delta^2 y_0 + \frac{u(u-1)(u-2)}{3!}\Delta^3 y_0 + \dots"
                        )
                        st.markdown("**Step 1:** Step size and u")
                        st.latex(rf"h = x_1 - x_0 = {h:.6f}")
                        st.latex(rf"u = \frac{{x - x_0}}{{h}} = \frac{{{target_x} - {xl[0]}}}{{{h:.6f}}} = {u:.6f}")
                        st.markdown("**Step 2:** Add every term")
                        show_table(steps_df, 8)
                        st.success(f"Sum of terms = {steps_df['Running Sum'].iloc[-1]:.8f}")

                    elif method == "Newton Backward":
                        h, u, steps_df = newton_steps(xl, yl, target_x, "backward")
                        st.latex(
                            r"f(x) = y_n + u\nabla y_n + \frac{u(u+1)}{2!}\nabla^2 y_n + \frac{u(u+1)(u+2)}{3!}\nabla^3 y_n + \dots"
                        )
                        st.markdown("**Step 1:** Step size and u")
                        st.latex(rf"h = x_1 - x_0 = {h:.6f}")
                        st.latex(rf"u = \frac{{x - x_n}}{{h}} = \frac{{{target_x} - {xl[-1]}}}{{{h:.6f}}} = {u:.6f}")
                        st.markdown("**Step 2:** Add every term")
                        show_table(steps_df, 8)
                        st.success(f"Sum of terms = {steps_df['Running Sum'].iloc[-1]:.8f}")

                    elif method == "Gauss Forward":
                        h, u, mid, steps_df = gauss_forward_steps(
                            xl, yl, target_x
                        )
                        st.latex(
                            r"f(x) = y_0 + u\Delta y_0 + \frac{u(u-1)}{2!}\Delta^2 y_{-1} + \frac{(u+1)u(u-1)}{3!}\Delta^3 y_{-1} + \dots"
                        )
                        st.markdown(
                            f"**Step 1:** Central point x₀ = {xl[mid]}, "
                            f"h = {h:.6f}, u = (x − x₀)/h = {u:.6f}\n\n"
                            "**Step 2:** Add every central-difference term"
                        )
                        show_table(steps_df, 8)
                        total = steps_df["Running Sum"].iloc[-1]
                        st.success(f"Sum of terms = {total:.8f}")

                        if not np.isclose(total, result):
                            st.info(
                                "This table may use a different central point "
                                "or number of terms than your gauss_forward module."
                            )

                    elif method == "Lagrange Interpolation":
                        steps_df, total = lagrange_steps(xl, yl, target_x)
                        st.latex(r"f(x) = \sum_{i=0}^{n} y_i L_i(x), \quad L_i(x) = \prod_{j \ne i}\frac{x - x_j}{x_i - x_j}")
                        st.markdown("**Step 1:** Compute each basis polynomial Lᵢ(x)")
                        show_table(steps_df, 8)
                        st.markdown("**Step 2:** Add yᵢ·Lᵢ(x)")
                        st.success(f"f({target_x}) = {total:.8f}")

                    elif method == "Hermite Interpolation":
                        st.latex(
                            r"H(x) = f[z_0] + f[z_0,z_1](x-z_0) + f[z_0,z_1,z_2](x-z_0)(x-z_1) + \dots"
                        )
                        st.markdown(
                            "Hermite interpolation matches **both the value and the "
                            "slope** at every data point."
                        )

                        st.markdown("**Step 1:** Repeat every node twice")
                        st.write(f"z = {np.round(hz, 6).tolist()}")

                        st.markdown(
                            "**Step 2:** Build the divided-difference table "
                            "(f[zᵢ, zᵢ] = f'(xᵢ) for repeated nodes)"
                        )
                        table_columns = ["z", "f[z]"] + [
                            f"Order {k}" for k in range(1, len(hz))
                        ]
                        table_df = pd.DataFrame(
                            np.column_stack([hz, hQ]), columns=table_columns
                        )
                        st.dataframe(
                            table_df.style.format(precision=6, na_rep=""),
                            width="stretch"
                        )

                        st.markdown(
                            "**Step 3:** The diagonal entries are the coefficients: "
                            f"{np.round(hcoef, 6).tolist()}"
                        )

                        st.markdown(f"**Step 4:** Evaluate H(x) at x = {target_x}")
                        terms_df, terms_total = hermite_terms(hz, hcoef, target_x)
                        show_table(terms_df, 8)
                        st.success(f"H({target_x}) = {terms_total:.8f}")

                    else:
                        st.markdown(
                            "**Cubic spline idea:** A separate cubic polynomial "
                            "is used on every interval [xᵢ, xᵢ₊₁].\n\n"
                            "Neighbouring cubics join smoothly (same value, slope "
                            "and curvature at each data point)."
                        )
                        interval = int(np.clip(
                            np.searchsorted(x_values, target_x) - 1,
                            0, len(x_values) - 2
                        ))
                        st.markdown(
                            f"**Step 1:** x = {target_x} lies in the interval "
                            f"[{xl[interval]}, {xl[interval + 1]}]\n\n"
                            f"**Step 2:** Evaluate that interval's cubic → "
                            f"**{result}**"
                        )

                graph_x = np.linspace(
                    min(x_values), max(x_values), 200
                )

                method_functions = {
                    "Newton Forward": newton_forward,
                    "Newton Backward": newton_backward,
                    "Gauss Forward": gauss_forward,
                    "Lagrange Interpolation": lagrange_interpolation,
                    "Spline Interpolation": spline_interpolation
                }

                if method == "Hermite Interpolation":
                    method_functions["Hermite Interpolation"] = (
                        lambda xs, ys, t: hermite_value(hz, hcoef, t)
                    )

                interpolation_function = method_functions[method]

                graph_y = [
                    interpolation_function(
                        x_values.tolist(),
                        y_values.tolist(),
                        value
                    )
                    for value in graph_x
                ]

                fig, ax = plt.subplots()

                ax.plot(graph_x, graph_y, label=method)
                ax.scatter(
                    x_values, y_values,
                    color="red", label="Given Data Points"
                )
                ax.scatter(
                    [target_x], [result],
                    color="green", label="Interpolated Point"
                )

                if method == "Hermite Interpolation":
                    span = (max(x_values) - min(x_values)) / (2 * len(x_values))

                    for xi, yi, di in zip(x_values, y_values, dy_values):
                        ax.plot(
                            [xi - span, xi + span],
                            [yi - di * span, yi + di * span],
                            color="orange", linewidth=2
                        )

                    ax.plot([], [], color="orange", label="Slope at nodes")

                ax.set_title(method)
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.grid(True)
                ax.legend()

                st.subheader("Interpolation Graph")
                st.pyplot(fig)
                plt.close(fig)

        except Exception as e:
            st.error(f"Error: {e}")


# ==========================================================
# LINEAR ALGEBRA
# ==========================================================

elif page == "Linear Algebra":
    page_header(
        "🧮 Linear Algebra Methods",
        "Solve systems, factorize matrices and see every row operation"
    )

    method = st.selectbox(
        "Select Linear Algebra Method",
        [
            "Gaussian Elimination",
            "Partial Pivoting",
            "Complete Pivoting",
            "Matrix Conditioning",
            "LU Factorization",
            "Cholesky Factorization",
            "Jacobi Iteration",
            "Gauss-Seidel Iteration",
            "Matrix Inversion",
            "Eigenvalues & Eigenvectors"
        ]
    )

    st.markdown("---")
    st.subheader("Matrix Input")

    matrix_input = st.text_area(
        "Enter Matrix A (commas between columns, semicolons between rows)",
        "4,1,1; 1,4,1; 1,1,4",
        height=100
    )

    st.caption("Example: 4,1,1; 1,4,1; 1,1,4")

    needs_vector = method in [
        "Gaussian Elimination",
        "Partial Pivoting",
        "Complete Pivoting",
        "Jacobi Iteration",
        "Gauss-Seidel Iteration"
    ]

    if needs_vector:
        vector_input = st.text_input("Enter Vector B", "6,6,6")

    if method in ["Jacobi Iteration", "Gauss-Seidel Iteration"]:
        initial_guess_input = st.text_input(
            "Initial Guess", "0,0,0"
        )

        iterations = st.number_input(
            "Maximum Iterations", min_value=1, value=100
        )

        iteration_tolerance = st.number_input(
            "Convergence Tolerance",
            min_value=0.000000001,
            value=0.000001,
            format="%.9f"
        )

    if st.button("Calculate", key="linear_algebra_calculate"):
        try:
            A = parse_matrix(matrix_input)

            st.markdown("---")
            st.subheader("Original Matrix")

            show_matrix(A, "Matrix A")
            show_matrix_graph(A, "Matrix Heatmap")

            if needs_vector:
                validate_square(A)
                B = parse_vector(vector_input)
                validate_system(A, B)

                st.subheader("Vector B")
                st.write(B)

                if method == "Gaussian Elimination":
                    result = gaussian_elimination(A, B)

                elif method == "Partial Pivoting":
                    result = partial_pivoting(A, B)

                elif method == "Complete Pivoting":
                    result = complete_pivoting(A, B)

                elif method == "Jacobi Iteration":
                    initial_guess = parse_vector(initial_guess_input)

                    result, history, converged = jacobi_iteration(
                        A, B, initial_guess,
                        int(iterations), iteration_tolerance
                    )

                else:
                    initial_guess = parse_vector(initial_guess_input)

                    result, history, converged = gauss_seidel_iteration(
                        A, B, initial_guess,
                        int(iterations), iteration_tolerance
                    )

                # ---------- Step-by-step ----------
                if method in [
                    "Gaussian Elimination", "Partial Pivoting", "Complete Pivoting"
                ]:
                    mode = {
                        "Gaussian Elimination": "none",
                        "Partial Pivoting": "partial",
                        "Complete Pivoting": "complete"
                    }[method]

                    st.markdown("---")
                    with st.expander("📝 Step-by-Step Solution", expanded=True):
                        st.markdown(
                            "Convert the system to an upper-triangular form using "
                            "row operations, then solve from the last equation upward."
                        )
                        render_elimination(A, B, mode)

                st.markdown("---")
                st.subheader("Solution")

                if "Iteration" in method and not converged:
                    st.warning(
                        "Not converged: these are only the last iterates, "
                        "not a reliable solution."
                    )

                st.dataframe(
                    pd.DataFrame({
                        "Variable": [
                            f"x{i + 1}" for i in range(len(result))
                        ],
                        "Value": result
                    }).style.format({"Value": "{:.8f}"}),
                    width="stretch"
                )

                residual = np.linalg.norm(A @ result - B)

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Residual Norm", f"{residual:.8e}")

                with col2:
                    st.metric("Number of Variables", len(result))

                if method in [
                    "Jacobi Iteration", "Gauss-Seidel Iteration"
                ]:
                    gs = method == "Gauss-Seidel Iteration"

                    with st.expander("📝 Step-by-Step Solution", expanded=True):
                        if gs:
                            st.latex(r"x_i^{(k+1)} = \frac{1}{a_{ii}}\left(b_i - \sum_{j<i} a_{ij}x_j^{(k+1)} - \sum_{j>i} a_{ij}x_j^{(k)}\right)")
                        else:
                            st.latex(r"x_i^{(k+1)} = \frac{1}{a_{ii}}\left(b_i - \sum_{j \ne i} a_{ij}x_j^{(k)}\right)")

                        dominant = all(
                            abs(A[i, i]) > np.sum(np.abs(A[i])) - abs(A[i, i])
                            for i in range(len(A))
                        )

                        if dominant:
                            st.success("Matrix is strictly diagonally dominant, so convergence is guaranteed.")
                        else:
                            st.warning("Matrix is not strictly diagonally dominant; convergence is not guaranteed.")

                        st.markdown(f"**Iteration 1 worked out** (initial guess = {np.round(initial_guess, 4)}):")

                        for line in first_iteration_lines(A, B, initial_guess, gs):
                            st.markdown(f"- {line}")

                    st.subheader("Iteration History")

                    history_array = np.asarray(history)

                    history_df = pd.DataFrame(
                        history_array,
                        columns=[
                            f"x{i + 1}" for i in range(A.shape[0])
                        ]
                    )

                    previous = np.vstack([initial_guess, history_array[:-1]])
                    history_df["Error ‖xₖ − xₖ₋₁‖"] = np.linalg.norm(
                        history_array - previous, axis=1
                    )

                    history_df.index = np.arange(1, len(history_df) + 1)
                    history_df.index.name = "Iteration"

                    st.dataframe(
                        history_df.style.format("{:.8f}"),
                        width="stretch"
                    )

                    if converged:
                        st.success("The method converged within the tolerance.")
                    else:
                        st.warning(
                            "The method did not reach the selected tolerance "
                            "within the maximum iterations. Try more iterations "
                            "or check whether the matrix is suitable."
                        )

                    if len(history_array) > 0:
                        fig, ax = plt.subplots(figsize=(8, 4))

                        for i in range(history_array.shape[1]):
                            ax.plot(
                                range(1, len(history_array) + 1),
                                history_array[:, i],
                                marker="o",
                                label=f"x{i + 1}"
                            )

                        ax.set_title(f"{method} Convergence")
                        ax.set_xlabel("Iteration")
                        ax.set_ylabel("Value")
                        ax.grid(True)
                        ax.legend()

                        st.pyplot(fig)
                        plt.close(fig)

                        fig, ax = plt.subplots(figsize=(8, 4))
                        ax.semilogy(
                            history_df.index,
                            np.maximum(history_df["Error ‖xₖ − xₖ₋₁‖"], 1e-18),
                            marker="o"
                        )
                        ax.set_title("Error vs Iteration")
                        ax.set_xlabel("Iteration")
                        ax.set_ylabel("Error (log scale)")
                        ax.grid(True)
                        st.pyplot(fig)
                        plt.close(fig)

            elif method == "Matrix Conditioning":
                condition_number = matrix_conditioning(A)

                st.subheader("Matrix Conditioning Result")
                st.metric("Condition Number", f"{condition_number:.6f}")

                if not np.isfinite(condition_number):
                    st.error("Matrix is singular or numerically singular.")
                elif condition_number < 10:
                    st.success("The matrix is well-conditioned.")
                elif condition_number < 1000:
                    st.warning("The matrix is moderately conditioned.")
                else:
                    st.error("The matrix is ill-conditioned.")

                st.write(
                    "Condition number measures sensitivity to small changes "
                    "in the input data."
                )

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    singular_values = np.linalg.svd(A, compute_uv=False)
                    st.latex(r"\kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}}")
                    st.markdown("**Step 1:** Find the singular values of A")
                    show_table(pd.DataFrame({
                        "Index": range(1, len(singular_values) + 1),
                        "Singular value σ": singular_values
                    }), 8)
                    st.markdown(
                        f"**Step 2:** σmax = {singular_values.max():.6f}, "
                        f"σmin = {singular_values.min():.6f}"
                    )
                    st.markdown(f"**Step 3:** κ(A) = {condition_number:.6f}")

                    fig, ax = plt.subplots(figsize=(6, 3.5))
                    ax.bar(range(1, len(singular_values) + 1), singular_values)
                    ax.set_title("Singular Values")
                    ax.set_xlabel("Index")
                    ax.grid(axis="y")
                    st.pyplot(fig)
                    plt.close(fig)

            elif method == "LU Factorization":
                validate_square(A)
                L, U = lu_factorization(A)

                st.subheader("LU Factorization Result")

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    st.latex(r"u_{ik} = a_{ik} - \sum_{m<i} l_{im}u_{mk}")
                    st.latex(r"l_{ki} = \frac{a_{ki} - \sum_{m<i} l_{km}u_{mi}}{u_{ii}}")

                    for i in range(len(A)):
                        st.markdown(f"**Stage {i + 1}**")
                        for k in range(i, len(A)):
                            st.markdown(
                                f"- u{i + 1}{k + 1} = {A[i, k]:.4f} − "
                                f"{np.dot(L[i, :i], U[:i, k]):.4f} = **{U[i, k]:.6f}**"
                            )
                        for k in range(i + 1, len(A)):
                            st.markdown(
                                f"- l{k + 1}{i + 1} = ({A[k, i]:.4f} − "
                                f"{np.dot(L[k, :i], U[:i, i]):.4f}) / {U[i, i]:.4f} "
                                f"= **{L[k, i]:.6f}**"
                            )

                col1, col2 = st.columns(2)

                with col1:
                    show_matrix(L, "Lower Triangular Matrix (L)")
                    show_matrix_graph(L, "L Matrix Heatmap")

                with col2:
                    show_matrix(U, "Upper Triangular Matrix (U)")
                    show_matrix_graph(U, "U Matrix Heatmap")

                reconstructed = L @ U
                show_matrix(reconstructed, "Reconstructed Matrix (L × U)")

                error = np.linalg.norm(A - reconstructed)
                st.metric("Reconstruction Error", f"{error:.8e}")

                if error < 1e-8:
                    st.success("LU Factorization verified successfully.")

            elif method == "Cholesky Factorization":
                validate_square(A)
                L = cholesky_factorization(A)

                st.subheader("Cholesky Factorization Result")

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    st.markdown("A is symmetric and positive definite, so A = L·Lᵀ.")
                    st.latex(r"l_{jj} = \sqrt{a_{jj} - \sum_{k<j} l_{jk}^2}, \quad l_{ij} = \frac{a_{ij} - \sum_{k<j} l_{ik}l_{jk}}{l_{jj}}")

                    for j in range(len(A)):
                        s = np.sum(L[j, :j] ** 2)
                        st.markdown(
                            f"- l{j + 1}{j + 1} = √({A[j, j]:.4f} − {s:.4f}) "
                            f"= **{L[j, j]:.6f}**"
                        )
                        for i in range(j + 1, len(A)):
                            s2 = np.dot(L[i, :j], L[j, :j])
                            st.markdown(
                                f"- l{i + 1}{j + 1} = ({A[i, j]:.4f} − {s2:.4f}) / "
                                f"{L[j, j]:.4f} = **{L[i, j]:.6f}**"
                            )

                show_matrix(L, "Lower Triangular Matrix (L)")
                show_matrix_graph(L, "Cholesky Matrix Heatmap")

                reconstructed = L @ L.T
                show_matrix(reconstructed, "Reconstructed Matrix (L × Lᵀ)")

                error = np.linalg.norm(A - reconstructed)
                st.metric("Reconstruction Error", f"{error:.8e}")

                if error < 1e-8:
                    st.success("Cholesky Factorization verified successfully.")

            elif method == "Matrix Inversion":
                inverse = matrix_inversion(A)

                st.subheader("Inverse Matrix")

                with st.expander("📝 Step-by-Step Solution (Gauss-Jordan)", expanded=True):
                    st.markdown(
                        "Write [A | I] and apply row operations until the left "
                        "side becomes I. The right side is then A⁻¹."
                    )

                    for k, (title, df) in enumerate(inverse_trace(A)):
                        st.markdown(f"**Step {k + 1}:** {title}")
                        st.dataframe(
                            df.style.format(precision=4),
                            width="stretch"
                        )

                show_matrix(inverse, "A⁻¹")
                show_matrix_graph(inverse, "Inverse Matrix Heatmap")

                identity = A @ inverse
                show_matrix(identity, "Verification: A × A⁻¹")

                error = np.linalg.norm(identity - np.eye(A.shape[0]))
                st.metric("Verification Error", f"{error:.8e}")

                if error < 1e-8:
                    st.success("Matrix inversion verified successfully.")

            elif method == "Eigenvalues & Eigenvectors":
                render_eigen(A)

        except Exception as e:
            st.error(f"Error: {e}")


# ==========================================================
# DIFFERENTIATION, ODEs & OPTIMIZATION
# ==========================================================

elif page == "Differentiation, ODEs & Optimization":
    page_header(
        "⚙️ Differentiation, ODEs & Optimization",
        "Runge-Kutta, orthogonalization and gradient descent with full working"
    )

    category = st.selectbox(
        "Select Category",
        ["ODE Methods", "Orthogonalization", "Optimization"]
    )

    st.markdown("---")

    # ------------------------------------------------------
    # ODE METHODS
    # ------------------------------------------------------

    if category == "ODE Methods":
        st.header("Ordinary Differential Equations")

        st.info(
            "Runge-Kutta 4th Order solves first-order differential equations."
        )

        function_input = st.text_input(
            "Enter dy/dx = f(x,y)", "x + y"
        )

        col1, col2 = st.columns(2)

        with col1:
            x0 = st.number_input("Initial X Value", value=0.0, format="%.6f")
            y0 = st.number_input("Initial Y Value", value=1.0, format="%.6f")

        with col2:
            h = st.number_input(
                "Step Size (h)", min_value=0.000001, value=0.1, format="%.6f")
            n = st.number_input(
                "Number of Steps", min_value=1, value=10, step=1
            )

        if st.button("Calculate", key="runge_kutta"):
            try:
                function = parse_ode_function(function_input)

                results = runge_kutta(
                    function, x0, y0, h, int(n)
                )

                final_x, final_y = results[-1]

                tab1, tab2, tab3 = st.tabs(
                    ["✅ Answer", "📝 Step-by-Step Solution", "📈 Graph"]
                )

                with tab1:
                    st.subheader("Runge-Kutta Results")

                    result_table = pd.DataFrame(
                        results, columns=["X Values", "Y Values"]
                    )

                    result_table.insert(
                        0, "Step", range(1, len(results) + 1)
                    )

                    st.dataframe(
                        result_table.style.format({
                            "X Values": "{:.6f}",
                            "Y Values": "{:.8f}"
                        }),
                        width="stretch"
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Final X", f"{final_x:.6f}")

                    with col2:
                        st.metric("Final Y", f"{final_y:.8f}")

                    st.success(
                        f"Final Approximate Solution: y({final_x}) = {final_y:.8f}"
                    )

                with tab2:
                    st.markdown("#### Formulas")
                    st.latex(r"k_1 = h f(x_n, y_n)")
                    st.latex(r"k_2 = h f\left(x_n + \tfrac{h}{2},\, y_n + \tfrac{k_1}{2}\right)")
                    st.latex(r"k_3 = h f\left(x_n + \tfrac{h}{2},\, y_n + \tfrac{k_2}{2}\right)")
                    st.latex(r"k_4 = h f(x_n + h,\, y_n + k_3)")
                    st.latex(r"y_{n+1} = y_n + \tfrac{1}{6}(k_1 + 2k_2 + 2k_3 + k_4)")

                    rows, cx, cy = [], float(x0), float(y0)

                    for i in range(int(n)):
                        k1 = h * safe_eval(function, cx, cy)
                        k2 = h * safe_eval(function, cx + h / 2, cy + k1 / 2)
                        k3 = h * safe_eval(function, cx + h / 2, cy + k2 / 2)
                        k4 = h * safe_eval(function, cx + h, cy + k3)
                        ny = cy + (k1 + 2 * k2 + 2 * k3 + k4) / 6

                        rows.append({
                            "Step": i + 1, "xₙ": cx, "yₙ": cy,
                            "k₁": k1, "k₂": k2, "k₃": k3, "k₄": k4,
                            "yₙ₊₁": ny
                        })

                        cx, cy = cx + h, ny

                    first = rows[0]
                    st.markdown("#### Step 1 worked out")
                    st.markdown(
                        f"- k₁ = {first['k₁']:.6f}\n"
                        f"- k₂ = {first['k₂']:.6f}\n"
                        f"- k₃ = {first['k₃']:.6f}\n"
                        f"- k₄ = {first['k₄']:.6f}\n"
                        f"- y₁ = {first['yₙ']:.6f} + "
                        f"({first['k₁']:.6f} + 2({first['k₂']:.6f}) + "
                        f"2({first['k₃']:.6f}) + {first['k₄']:.6f}) / 6 "
                        f"= **{first['yₙ₊₁']:.8f}**"
                    )

                    st.markdown("#### All steps")
                    show_table(pd.DataFrame(rows), 8)

                with tab3:
                    graph_x = [x0] + [point[0] for point in results]
                    graph_y = [y0] + [point[1] for point in results]

                    fig, ax = plt.subplots(figsize=(8, 4))

                    ax.plot(
                        graph_x, graph_y,
                        marker="o", label="Runge-Kutta Solution"
                    )

                    ax.set_title("Runge-Kutta 4th Order")
                    ax.set_xlabel("X")
                    ax.set_ylabel("Y")
                    ax.grid(True)
                    ax.legend()

                    st.pyplot(fig)
                    plt.close(fig)

            except Exception as e:
                st.error(f"Error: {e}")

    # ------------------------------------------------------
    # ORTHOGONALIZATION
    # ------------------------------------------------------

    elif category == "Orthogonalization":
        st.header("Orthogonalization Methods")

        method = st.selectbox(
            "Select Method",
            [
                "Gram-Schmidt Orthonormalization",
                "QR Factorization",
                "Singular Value Decomposition (SVD)"
            ]
        )

        matrix_input = st.text_area(
            "Enter Matrix A",
            "1,1; 1,0; 0,1",
            height=100
        )

        st.caption("Example: 1,1; 1,0; 0,1")

        if st.button("Calculate", key="orthogonalization_calculate"):
            try:
                A = parse_matrix(matrix_input)

                st.subheader("Original Matrix")
                show_matrix(A, "Matrix A")

                if method == "Gram-Schmidt Orthonormalization":
                    if A.shape[0] < A.shape[1]:
                        raise ValueError(
                            "Number of rows must be greater than or equal to columns."
                        )

                    if np.linalg.matrix_rank(A) < A.shape[1]:
                        raise ValueError("Columns must be linearly independent.")

                    Q = gram_schmidt(A.T).T

                    with st.expander("📝 Step-by-Step Solution", expanded=True):
                        st.latex(r"u_k = v_k - \sum_{j<k} (u_k \cdot q_j)\,q_j, \qquad q_k = \frac{u_k}{\|u_k\|}")
                        st.markdown("The columns of A are used as the vectors v₁, v₂, ...")

                        for title, lines in gram_schmidt_steps(A.T):
                            st.markdown(f"**{title}**")
                            for line in lines:
                                st.markdown(f"- {line}")

                    st.subheader("Orthonormal Vectors")
                    show_matrix(Q, "Orthonormal Matrix")

                    dot_products = Q.T @ Q
                    show_matrix(dot_products, "Qᵀ × Q (should be I)")

                    error = np.linalg.norm(
                        dot_products - np.eye(Q.shape[1])
                    )

                    st.metric("Orthogonality Error", f"{error:.8e}")

                    if error < 1e-8:
                        st.success("Vectors are orthonormal.")

                    show_matrix_graph(Q, "Orthonormal Matrix Heatmap")

                elif method == "QR Factorization":
                    Q, R = qr_factorization(A)

                    st.subheader("QR Factorization Result")

                    with st.expander("📝 Step-by-Step Solution", expanded=True):
                        st.markdown("Modified Gram-Schmidt is applied column by column.")
                        st.latex(r"r_{ii} = \|v_i\|, \quad q_i = \frac{v_i}{r_{ii}}, \quad r_{ij} = q_i \cdot v_j, \quad v_j \leftarrow v_j - r_{ij}q_i")

                        for i in range(R.shape[0]):
                            st.markdown(f"- r{i + 1}{i + 1} = ‖v{i + 1}‖ = **{R[i, i]:.6f}**, "
                                        f"q{i + 1} = {np.round(Q[:, i], 6)}")
                            for j in range(i + 1, R.shape[1]):
                                st.markdown(
                                    f"- r{i + 1}{j + 1} = q{i + 1}·v{j + 1} = **{R[i, j]:.6f}**"
                                )

                    col1, col2 = st.columns(2)

                    with col1:
                        show_matrix(Q, "Orthogonal Matrix (Q)")

                    with col2:
                        show_matrix(R, "Upper Triangular Matrix (R)")

                    reconstructed = Q @ R
                    show_matrix(reconstructed, "Reconstructed Matrix")

                    error = np.linalg.norm(A - reconstructed)
                    orthogonal_error = np.linalg.norm(
                        Q.T @ Q - np.eye(Q.shape[1])
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("Reconstruction Error", f"{error:.8e}")

                    with col2:
                        st.metric("Orthogonality Error", f"{orthogonal_error:.8e}")

                    if error < 1e-8 and orthogonal_error < 1e-8:
                        st.success("QR Factorization verified successfully.")

                    show_matrix_graph(Q, "Q Matrix Heatmap")
                    show_matrix_graph(R, "R Matrix Heatmap")

                else:
                    U, S, VT = svd_decomposition(A)

                    st.subheader("SVD Results")

                    with st.expander("📝 Step-by-Step Solution", expanded=True):
                        st.latex(r"A = U\,\Sigma\,V^T, \qquad \sigma_i = \sqrt{\lambda_i(A^TA)}")
                        eigenvalues = np.sort(np.linalg.eigvalsh(A.T @ A))[::-1]
                        eigenvalues = eigenvalues[:len(S)]
                        st.markdown("**Step 1:** Compute AᵀA and its eigenvalues")
                        show_matrix(A.T @ A, "AᵀA")
                        st.markdown("**Step 2:** Singular values = square roots of eigenvalues")
                        show_table(pd.DataFrame({
                            "Eigenvalue λ": eigenvalues,
                            "Singular value σ = √λ": np.sqrt(np.maximum(eigenvalues, 0)),
                            "σ from SVD": S
                        }), 8)
                        st.markdown("**Step 3:** Columns of U and rows of Vᵀ give the singular vectors.")

                    st.subheader("Singular Vectors and Values")

                    col1, col2 = st.columns(2)

                    with col1:
                        show_matrix(U, "U Matrix")

                    with col2:
                        show_matrix(VT, "V Transpose Matrix")

                    st.dataframe(
                        pd.DataFrame({"Singular Value": S}),
                        width="stretch"
                    )

                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.bar(range(1, len(S) + 1), S)
                    ax.set_title("Singular Values")
                    ax.set_xlabel("Index")
                    ax.set_ylabel("Value")
                    ax.grid(axis="y")

                    st.pyplot(fig)
                    plt.close(fig)

                    reconstructed = U @ np.diag(S) @ VT

                    show_matrix(
                        reconstructed, "U × Σ × Vᵀ"
                    )

                    error = np.linalg.norm(A - reconstructed)
                    st.metric("Reconstruction Error", f"{error:.8e}")

                    if error < 1e-8:
                        st.success("SVD verified successfully.")

            except Exception as e:
                st.error(f"Error: {e}")

    # ------------------------------------------------------
    # OPTIMIZATION
    # ------------------------------------------------------

    elif category == "Optimization":
        st.header("Optimization Methods")

        st.info(
            "Gradient Descent updates variables in the opposite "
            "direction of the gradient."
        )

        gradient_input = st.text_input(
            "Enter Gradient Components",
            "2*x, 2*y"
        )

        initial_point_input = st.text_input(
            "Enter Initial Point",
            "5, 5"
        )

        col1, col2 = st.columns(2)

        with col1:
            learning_rate = st.number_input(
                "Learning Rate",
                min_value=0.000001,
                value=0.1, format="%.6f")

        with col2:
            iterations = st.number_input(
                "Number of Iterations",
                min_value=1,
                value=100,
                step=1
            )

        tolerance = st.number_input(
            "Tolerance",
            min_value=0.000000001,
            value=0.000001,
            format="%.9f"
        )

        if st.button("Calculate", key="gradient_descent_calculate"):
            try:
                initial_point = np.array(
                    parse_values(initial_point_input), dtype=float
                )

                gradient_expressions = [
                    expression.strip()
                    for expression in gradient_input.split(",")
                ]

                if len(gradient_expressions) != len(initial_point):
                    raise ValueError(
                        "Number of gradient components must match "
                        "the number of initial variables."
                    )

                # Support both x,y,z and x0,x1,x2 naming.
                standard_variables = list(
                    sp.symbols("x y z w v u")
                )

                if len(initial_point) > len(standard_variables):
                    raise ValueError(
                        "This GUI supports up to 6 gradient variables."
                    )

                variables = standard_variables[:len(initial_point)]

                indexed_variables = list(
                    sp.symbols(f"x0:{len(initial_point)}")
                )

                expressions = []

                for expression in gradient_expressions:
                    expr = parse_expression(
                        expression,
                        [str(v) for v in variables + indexed_variables]
                    )

                    # Convert x0, x1, ... to x, y, ...
                    substitutions = {
                        indexed_variables[i]: variables[i]
                        for i in range(len(variables))
                    }

                    expr = expr.subs(substitutions)
                    expressions.append(expr)

                allowed_symbols = set(variables)

                for expr in expressions:
                    if not expr.free_symbols.issubset(allowed_symbols):
                        raise ValueError(
                            "Use x, y, z, w, v, u or x0, x1, x2 "
                            "as variable names."
                        )

                gradient_functions = [
                    sp.lambdify(variables, expr, modules=["numpy"])
                    for expr in expressions
                ]

                def gradient(point):
                    return np.array(
                        [
                            float(function(*point))
                            for function in gradient_functions
                        ],
                        dtype=float
                    )

                result, history, converged = gradient_descent(
                    gradient,
                    initial_point,
                    learning_rate,
                    int(iterations),
                    tolerance
                )

                tab1, tab2, tab3 = st.tabs(
                    ["✅ Answer", "📝 Step-by-Step Solution", "📈 Graphs"]
                )

                history_array = np.asarray(history)

                with tab1:
                    st.subheader("Gradient Descent Results")

                    st.dataframe(
                        pd.DataFrame({
                            "Variable": [
                                f"x{i + 1}" for i in range(len(result))
                            ],
                            "Optimal Value": result
                        }).style.format({"Optimal Value": "{:.8f}"}),
                        width="stretch"
                    )

                    if converged:
                        st.success(f"Optimal Point: {result}")
                    else:
                        st.warning(f"Last point (not converged): {result}")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Final Gradient Magnitude",
                        f"{np.linalg.norm(gradient(result)):.8e}"
                    )

                    col2.metric(
                        "Iterations Performed",
                        len(history) - 1
                    )

                    if converged:
                        st.success("Gradient Descent converged.")
                    else:
                        st.warning(
                            "Maximum iterations reached. The gradient "
                            "may not have reached the selected tolerance."
                        )

                with tab2:
                    st.markdown("#### Formula")
                    st.latex(r"x_{k+1} = x_k - \alpha \nabla f(x_k)")
                    st.markdown(
                        f"Learning rate α = **{learning_rate}**, "
                        f"gradient = ({', '.join(str(e) for e in expressions)})"
                    )

                    st.markdown("#### First iterations worked out")

                    for k in range(min(3, len(history_array) - 1)):
                        p = history_array[k]
                        g = gradient(p)
                        st.markdown(
                            f"- **Iteration {k + 1}:** x = {np.round(p, 6)}, "
                            f"∇f = {np.round(g, 6)} → "
                            f"x_new = x − {learning_rate}·∇f = "
                            f"**{np.round(history_array[k + 1], 6)}**"
                        )

                    rows = []

                    for k, p in enumerate(history_array):
                        g = gradient(p)
                        row = {"Iteration": k}

                        for i, v in enumerate(p):
                            row[f"x{i + 1}"] = v

                        for i, v in enumerate(g):
                            row[f"∇f{i + 1}"] = v

                        row["‖∇f‖"] = np.linalg.norm(g)
                        rows.append(row)

                    st.markdown("#### Iteration History")
                    show_table(pd.DataFrame(rows), 8)

                with tab3:
                    fig, ax = plt.subplots(figsize=(8, 4))

                    for i in range(history_array.shape[1]):
                        ax.plot(
                            range(len(history_array)),
                            history_array[:, i],
                            marker="o",
                            label=f"x{i + 1}"
                        )

                    ax.set_title("Gradient Descent Convergence")
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("Variable Value")
                    ax.grid(True)
                    ax.legend()

                    st.pyplot(fig)
                    plt.close(fig)

                    if history_array.shape[1] == 2:
                        fig, ax = plt.subplots(figsize=(6, 5))
                        ax.plot(
                            history_array[:, 0], history_array[:, 1],
                            marker="o", color="purple"
                        )
                        ax.scatter(*history_array[0], color="green", s=80, label="Start", zorder=5)
                        ax.scatter(*history_array[-1], color="red", s=80, label="End", zorder=5)
                        ax.set_title("Path of Descent (x vs y)")
                        ax.set_xlabel("x")
                        ax.set_ylabel("y")
                        ax.grid(True)
                        ax.legend()
                        st.pyplot(fig)
                        plt.close(fig)

            except Exception as e:
                st.error(f"Error: {e}")


# ==========================================================
# NUMERICAL ERRORS
# ==========================================================

elif page == "Numerical Errors":
    page_header(
        "⚠️ Numerical Errors",
        "Understand how errors arise and how they are measured"
    )

    st.write(
        "This section implements different numerical error analysis techniques."
    )

    method = st.selectbox(
        "Select Numerical Error Method",
        [
            "Absolute Error",
            "Relative Error",
            "Percentage Error",
            "Round-off Error",
            "Truncation Error",
            "Floating Point Representation",
            "Catastrophic Cancellation"
        ]
    )

    st.markdown("---")

    # ------------------------------------------------------
    # ABSOLUTE ERROR
    # ------------------------------------------------------

    if method == "Absolute Error":
        st.subheader("Absolute Error")

        exact_value = st.number_input(
            "Enter Exact Value",
            value=10.0,
            format="%.10f",
            key="absolute_exact"
        )

        approximate_value = st.number_input(
            "Enter Approximate Value",
            value=9.8,
            format="%.10f",
            key="absolute_approx"
        )

        if st.button("Calculate", key="absolute_error"):
            error = abs(exact_value - approximate_value)

            col1, col2, col3 = st.columns(3)

            col1.metric("Exact Value", f"{exact_value:.10f}")
            col2.metric("Approximate Value", f"{approximate_value:.10f}")
            col3.metric("Absolute Error", f"{error:.10f}")

            st.success(f"Absolute Error = {error}")

            with st.expander("📝 Step-by-Step Solution", expanded=True):
                st.latex(r"E_a = |x_{exact} - x_{approx}|")
                st.latex(
                    rf"E_a = |{exact_value} - {approximate_value}| = {error:.10f}"
                )

            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.bar(["Exact", "Approximate"], [exact_value, approximate_value],
                   color=["#243b55", "#3d638a"])
            ax.set_title("Exact vs Approximate")
            ax.grid(axis="y")
            st.pyplot(fig)
            plt.close(fig)

    # ------------------------------------------------------
    # RELATIVE ERROR
    # ------------------------------------------------------

    elif method == "Relative Error":
        st.subheader("Relative Error")

        true_value = st.number_input(
            "Enter True Value",
            value=10.0,
            format="%.10f",
            key="relative_true"
        )

        approximate_value = st.number_input(
            "Enter Approximate Value",
            value=9.8,
            format="%.10f",
            key="relative_approx"
        )

        if st.button("Calculate", key="relative_error"):
            if true_value == 0:
                st.error("True value cannot be zero.")
            else:
                absolute = abs(true_value - approximate_value)
                relative = absolute / abs(true_value)

                col1, col2 = st.columns(2)
                col1.metric("Absolute Error", f"{absolute:.10f}")
                col2.metric("Relative Error", f"{relative:.10f}")

                st.success(f"Relative Error = {relative}")

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    st.markdown("**Step 1:** Absolute error")
                    st.latex(rf"E_a = |{true_value} - {approximate_value}| = {absolute:.10f}")
                    st.markdown("**Step 2:** Divide by the true value")
                    st.latex(rf"E_r = \frac{{E_a}}{{|x_{{true}}|}} = \frac{{{absolute:.10f}}}{{{abs(true_value)}}} = {relative:.10f}")

    # ------------------------------------------------------
    # PERCENTAGE ERROR
    # ------------------------------------------------------

    elif method == "Percentage Error":
        st.subheader("Percentage Error")

        true_value = st.number_input(
            "Enter True Value",
            value=10.0,
            format="%.10f",
            key="percentage_true"
        )

        approximate_value = st.number_input(
            "Enter Approximate Value",
            value=9.8,
            format="%.10f",
            key="percentage_approx"
        )

        if st.button("Calculate", key="percentage_error"):
            if true_value == 0:
                st.error("True value cannot be zero.")
            else:
                absolute = abs(true_value - approximate_value)
                relative = absolute / abs(true_value)
                percentage = relative * 100

                col1, col2, col3 = st.columns(3)
                col1.metric("Absolute Error", f"{absolute:.10f}")
                col2.metric("Relative Error", f"{relative:.10f}")
                col3.metric("Percentage Error", f"{percentage:.6f}%")

                st.success(f"Percentage Error = {percentage:.6f}%")

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    st.markdown("**Step 1:** Absolute error")
                    st.latex(rf"E_a = |{true_value} - {approximate_value}| = {absolute:.10f}")
                    st.markdown("**Step 2:** Relative error")
                    st.latex(rf"E_r = \frac{{E_a}}{{|x_{{true}}|}} = {relative:.10f}")
                    st.markdown("**Step 3:** Convert to percentage")
                    st.latex(rf"E_\% = E_r \times 100 = {percentage:.6f}\%")

                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.bar(
                    ["Absolute", "Relative", "Percentage"],
                    [absolute, relative, percentage],
                    color=["#243b55", "#3d638a", "#6b9ac4"]
                )
                ax.set_title("Error Comparison")
                ax.grid(axis="y")
                st.pyplot(fig)
                plt.close(fig)

    # ------------------------------------------------------
    # ROUND-OFF ERROR
    # ------------------------------------------------------

    elif method == "Round-off Error":
        st.subheader("Round-off Error")

        number = st.number_input(
            "Enter Original Number",
            value=3.14159265,
            format="%.10f",
            key="round_number"
        )

        decimal_places = st.number_input(
            "Enter Decimal Places",
            min_value=0,
            max_value=15,
            value=3,
            step=1,
            key="round_places"
        )

        if st.button("Calculate", key="round_off_error"):
            rounded_number = decimal_cut(
                number, int(decimal_places), ROUND_HALF_UP
            )
            error = abs(number - rounded_number)

            col1, col2, col3 = st.columns(3)
            col1.metric("Original Number", f"{number:.10f}")
            col2.metric("Rounded Number", f"{rounded_number:.10f}")
            col3.metric("Round-off Error", f"{error:.10f}")

            st.success(f"Round-off Error = {error}")

            with st.expander("📝 Step-by-Step Solution", expanded=True):
                st.markdown(
                    f"**Step 1:** Round {number} to {int(decimal_places)} decimal places "
                    f"→ **{rounded_number}**"
                )
                st.markdown("**Step 2:** Round-off error")
                st.latex(rf"E = |{number} - {rounded_number}| = {error:.10f}")
                st.caption(
                    f"Maximum possible round-off error for this many places is "
                    f"0.5 × 10^(−{int(decimal_places)}) = {0.5 * 10 ** (-int(decimal_places))}"
                )

    # ------------------------------------------------------
    # TRUNCATION ERROR
    # ------------------------------------------------------

    elif method == "Truncation Error":
        st.subheader("Truncation Error")

        number = st.number_input(
            "Enter Original Number",
            value=3.14159265,
            format="%.10f",
            key="trunc_number"
        )

        decimal_places = st.number_input(
            "Enter Decimal Places",
            min_value=0,
            max_value=15,
            value=3,
            step=1,
            key="trunc_places"
        )

        if st.button("Calculate", key="truncation_error"):
            factor = 10 ** int(decimal_places)
            truncated_number = decimal_cut(
                number, int(decimal_places), ROUND_DOWN
            )
            error = abs(number - truncated_number)

            col1, col2, col3 = st.columns(3)
            col1.metric("Original Number", f"{number:.10f}")
            col2.metric("Truncated Number", f"{truncated_number:.10f}")
            col3.metric("Truncation Error", f"{error:.10f}")

            st.success(f"Truncation Error = {error}")

            with st.expander("📝 Step-by-Step Solution", expanded=True):
                st.markdown(
                    f"**Step 1:** Multiply by 10^{int(decimal_places)} = {factor} "
                    f"→ {Decimal(str(number)) * factor}"
                )
                st.markdown(
                    f"**Step 2:** Cut off the fractional part "
                    f"→ {math.trunc(Decimal(str(number)) * factor)}"
                )
                st.markdown(
                    f"**Step 3:** Divide by {factor} → **{truncated_number}**"
                )
                st.latex(rf"E = |{number} - {truncated_number}| = {error:.10f}")

    # ------------------------------------------------------
    # FLOATING POINT REPRESENTATION
    # ------------------------------------------------------

    elif method == "Floating Point Representation":
        st.subheader("Floating Point Representation")

        st.info(
            "This method displays IEEE 754 single-precision 32-bit representation."
        )

        number = st.number_input(
            "Enter Number",
            value=12.5,
            format="%.10f",
            key="floating_number"
        )

        if st.button("Calculate", key="floating_point"):
            try:
                packed = struct.pack("!f", number)

                binary = "".join(
                    format(byte, "08b") for byte in packed
                )

                sign = binary[0]
                exponent = binary[1:9]
                mantissa = binary[9:]

                st.subheader("IEEE 754 Representation")
                st.write(f"**Number:** {number}")
                st.code(binary)

                col1, col2, col3 = st.columns(3)
                col1.metric("Sign Bit", sign)
                col2.metric("Exponent", exponent)
                col3.metric("Mantissa Length", f"{len(mantissa)} bits")

                st.dataframe(
                    pd.DataFrame({
                        "Component": ["Sign", "Exponent", "Mantissa"],
                        "Bits": [sign, exponent, mantissa],
                        "Number of Bits": [1, 8, 23]
                    }),
                    width="stretch"
                )

                st.write("**Sign Bit:** 0 means positive, 1 means negative.")
                st.write("**Exponent:** Contains the biased exponent.")
                st.write("**Mantissa:** Contains the significant fraction bits.")

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    s_val = int(sign)
                    e_val = int(exponent, 2)
                    m_val = int(mantissa, 2)

                    st.latex(r"value = (-1)^{S} \times (1 + M) \times 2^{E - 127}")
                    st.markdown(f"**Step 1:** Sign bit S = {s_val} → "
                                f"{'negative' if s_val else 'positive'}")
                    st.markdown(f"**Step 2:** Exponent bits `{exponent}` = {e_val}, "
                                f"so real exponent = {e_val} − 127 = **{e_val - 127}**")
                    st.markdown(f"**Step 3:** Mantissa bits `{mantissa}` = {m_val}, "
                                f"so M = {m_val} / 2²³ = **{m_val / 2 ** 23:.10f}**")

                    if e_val not in (0, 255):
                        rebuilt = (-1) ** s_val * (1 + m_val / 2 ** 23) * 2.0 ** (e_val - 127)
                        st.markdown(
                            f"**Step 4:** value = (−1)^{s_val} × (1 + {m_val / 2 ** 23:.10f}) "
                            f"× 2^{e_val - 127} = **{rebuilt}**"
                        )

                    elif e_val == 0:
                        rebuilt = (-1) ** s_val * (m_val / 2 ** 23) * 2.0 ** -126
                        st.markdown(
                            "**Step 4:** Exponent is all zeros (zero/subnormal): "
                            f"value = (−1)^S × M × 2^-126 = **{rebuilt}**"
                        )

                    stored = struct.unpack("!f", packed)[0]
                    st.markdown(
                        f"**Stored 32-bit value:** {stored!r}  \n"
                        f"**Representation error:** {abs(number - stored):.3e}"
                    )

            except (OverflowError, struct.error):
                st.error(
                    "Number is too large for 32-bit floating point representation."
                )

            except Exception as e:
                st.error(str(e))

    # ------------------------------------------------------
    # CATASTROPHIC CANCELLATION
    # ------------------------------------------------------

    elif method == "Catastrophic Cancellation":
        st.subheader("Catastrophic Cancellation")

        st.info(
            "Catastrophic Cancellation occurs when two nearly equal numbers "
            "are subtracted, causing loss of significant digits."
        )

        col1, col2 = st.columns(2)

        with col1:
            a_input = st.text_input(
                "Enter First Number",
                "1.0000001",
                key="cancellation_a"
            )

        with col2:
            b_input = st.text_input(
                "Enter Second Number",
                "1.0000000",
                key="cancellation_b"
            )

        if st.button("Calculate", key="catastrophic_cancellation"):
            try:

                a_decimal = Decimal(a_input.strip())
                b_decimal = Decimal(b_input.strip())

                if not a_decimal.is_finite() or not b_decimal.is_finite():
                    raise ValueError("Enter finite decimal numbers.")

                # High-precision reference from original entered strings.
                with localcontext() as context:
                    context.prec = 50
                    exact_result = a_decimal - b_decimal

                # Standard floating-point subtraction.
                a_float = float(a_decimal)
                b_float = float(b_decimal)
                direct_result = a_float - b_float

                if not np.isfinite(direct_result):
                    raise ValueError("Numbers are too large for floating point.")

                difference = abs(
                    exact_result - Decimal.from_float(direct_result)
                )

                st.subheader("Result")

                st.write(f"**First Number:** {a_decimal}")
                st.write(f"**Second Number:** {b_decimal}")
                st.write(f"**Direct Subtraction:** {direct_result:.17g}")
                st.write(f"**High Precision Result:** {exact_result}")
                st.write(f"**Difference:** {difference}")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Floating-Point Result",
                        f"{direct_result:.15g}"
                    )

                with col2:
                    st.metric(
                        "Difference from High Precision",
                        f"{float(difference):.8e}"
                    )

                if difference != 0:
                    st.warning(
                        "A difference from the high-precision reference was detected."
                    )
                else:
                    st.success(
                        "No difference was detected for these input values."
                    )

                with st.expander("📝 Step-by-Step Solution", expanded=True):
                    st.markdown(
                        f"**Step 1:** Convert both numbers to floating point "
                        f"(binary approximations):\n\n"
                        f"- a = `{a_float:.17g}`\n- b = `{b_float:.17g}`"
                    )
                    st.markdown(
                        f"**Step 2:** Subtract in floating point → "
                        f"`{direct_result:.17g}`"
                    )
                    st.markdown(
                        f"**Step 3:** Subtract using 50-digit precision → "
                        f"`{exact_result}`"
                    )
                    st.markdown(
                        f"**Step 4:** Difference between them → `{difference}`"
                    )

                    if exact_result != 0:
                        relative = difference / abs(exact_result)
                        st.markdown(
                            f"**Step 5:** Relative error of the subtraction = "
                            f"`{float(relative):.3e}`"
                        )
                        st.caption(
                            "The leading digits of a and b cancel, so only the "
                            "last few digits remain — and those carry the "
                            "round-off errors of the original numbers."
                        )

                fig, ax = plt.subplots(figsize=(6, 3.5))
                ax.bar(
                    ["Floating-Point", "High Precision"],
                    [float(direct_result), float(exact_result)],
                    color=["#d9534f", "#5cb85c"]
                )
                ax.set_title("Subtraction Result Comparison")
                ax.grid(axis="y")
                st.pyplot(fig)
                plt.close(fig)

            except (InvalidOperation, ValueError) as e:
                st.error(f"Invalid input: {e}")

            except Exception as e:
                st.error(str(e))
