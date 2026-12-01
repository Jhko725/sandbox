"""The content hash of NumPy arrays."""

import hashlib

import numpy as np
from jaxtyping import Shaped


def hash_arrays(*arrays: Shaped[np.ndarray, "..."]) -> str:
    """The SHA-256 hex digest of `arrays` in order, each as its dtype, its shape and
    its bytes in C order.

    **Arguments:**

    - `arrays`: the arrays, hashed one after the other.

    **Returns:**

    The 64-character hexadecimal digest. Two sequences of arrays have the same digest
    exactly when their dtypes, shapes and values agree bit for bit.
    """
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()
