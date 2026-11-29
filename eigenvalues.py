"""Eigenvalues and eigenvectors of a square matrix: A v = lambda v."""

import numpy as np


def _validate_matrix(A):
    A = np.array(A, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.size == 0:
        raise ValueError("Matrix must be square and non-empty.")

    if not np.all(np.isfinite(A)):
        raise ValueError("Matrix values must be finite.")

    return A


def characteristic_polynomial(A):
    """Coefficients of det(lambda*I - A), highest power first."""
    A = _validate_matrix(A)
    return np.real(np.poly(A))


def eigen_decomposition(A):
    """
    All eigenvalues and unit eigenvectors.

    Returns (values, vectors). vectors[:, i] belongs to values[i].
    Sorted by |lambda| (largest first). Results may be complex.
    """
    A = _validate_matrix(A)

    if np.allclose(A, A.T, rtol=1e-12, atol=1e-12):
        values, vectors = np.linalg.eigh(A)      # symmetric: always real
    else:
        values, vectors = np.linalg.eig(A)

    order = sorted(
        range(len(values)),
        key=lambda i: (-abs(values[i]), -values[i].real, -values[i].imag)
    )
    values = values[order]
    vectors = vectors[:, order].copy()

    # Fix the arbitrary sign/phase: largest component becomes positive.
    for i in range(vectors.shape[1]):
        v = vectors[:, i]
        pivot = v[np.argmax(np.abs(v))]
        vectors[:, i] = v * (np.conj(pivot) / abs(pivot)) / np.linalg.norm(v)

    return values, vectors


def power_method(A, x0=None, tolerance=1e-8, max_iterations=500):
    """
    Dominant (largest magnitude) eigenvalue and its eigenvector.

    Returns (eigenvalue, eigenvector, history, converged).
    Each history item: (iteration, eigenvalue, vector, residual).
    """
    A = _validate_matrix(A)
    n = len(A)

    # A non-uniform start avoids the common case where (1,1,...,1)
    # is already a non-dominant eigenvector.
    x = np.arange(1, n + 1, dtype=float) if x0 is None else np.array(x0, dtype=float)

    if x.shape != (n,):
        raise ValueError("Initial vector dimensions do not match.")

    if not np.all(np.isfinite(x)) or np.linalg.norm(x) == 0:
        raise ValueError("Initial vector must be finite and non-zero.")

    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Tolerance and iterations must be positive.")

    x = x / np.linalg.norm(x)
    history = []
    converged = False

    for k in range(1, int(max_iterations) + 1):
        y = A @ x
        norm = np.linalg.norm(y)

        if norm == 0:
            # A x = 0, so x is an eigenvector with eigenvalue 0. This says
            # nothing about the dominant eigenvalue.
            raise ValueError(
                "A·x became zero. Choose a different initial vector."
            )

        x = y / norm
        eigenvalue = float(x @ A @ x)            # Rayleigh quotient
        residual = float(np.linalg.norm(A @ x - eigenvalue * x))
        history.append((k, eigenvalue, x.copy(), residual))

        if residual <= tolerance * max(1.0, abs(eigenvalue)):
            converged = True
            break

    if x[np.argmax(np.abs(x))] < 0:
        x = -x

    return eigenvalue, x, history, converged
