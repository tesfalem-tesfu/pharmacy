import pandas as pd


def load_data(file_path):
    """Load CSV and create user-item matrix."""
    df = pd.read_csv(file_path)
    user_item_matrix = df.pivot_table(
        index="user_id", columns="item_id", values="rating"
    ).fillna(0)
    return user_item_matrix
