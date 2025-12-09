# src/similarity.py
import pandas as pd
import numpy as np
from numpy.linalg import norm


def compute_similarity(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Compute user-to-user cosine similarity matrix.
    Input: user_item_matrix (rows = users, columns = items)
    Output: similarity DataFrame (same index/columns as input)
    """
    n_users = matrix.shape[0]
    sim_matrix = np.zeros((n_users, n_users))

    # Get the actual values as numpy array for speed
    ratings = matrix.values

    for i in range(n_users):
        for j in range(n_users):
            if i == j:
                continue

            # Extract rating vectors
            vec_i = ratings[i]
            vec_j = ratings[j]

            # Avoid division by zero
            norm_i = norm(vec_i)
            norm_j = norm(vec_j)
            if norm_i > 0 and norm_j > 0:
                sim_matrix[i, j] = np.dot(vec_i, vec_j) / (norm_i * norm_j)
            # else: similarity stays 0

    # Convert back to DataFrame with proper user ids
    return pd.DataFrame(sim_matrix, index=matrix.index, columns=matrix.index)
