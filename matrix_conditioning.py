import numpy as np

def matrix_conditioning(A):

    condition_number = np.linalg.cond(A)

    return condition_number