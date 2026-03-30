import pandas as pd
import numpy as np
import os

def split_edges(input_path: str, output_dir: str, test_ratio: float = 0.2, seed: int = 42):
    """
    Split edges into train/test sets.
    Strategy: for each customer, hold out 20% of their purchases as test.
    This is called 'leave-k-out' evaluation — standard in recommender systems.
    """
    np.random.seed(seed)
    edges = pd.read_csv(input_path)

    train_edges = []
    test_edges  = []

    for customer_idx, group in edges.groupby("customer_idx"):
        if len(group) < 5:
            # Customers with fewer than 5 purchases go entirely to train
            # Not enough signal to evaluate on
            train_edges.append(group)
            continue

        n_test = max(1, int(len(group) * test_ratio))
        test_idx  = group.sample(n=n_test, random_state=seed).index
        train_idx = group.index.difference(test_idx)

        train_edges.append(group.loc[train_idx])
        test_edges.append(group.loc[test_idx])

    train_df = pd.concat(train_edges).reset_index(drop=True)
    test_df  = pd.concat(test_edges).reset_index(drop=True)

    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(f"{output_dir}/train_edges.csv", index=False)
    test_df.to_csv(f"{output_dir}/test_edges.csv",  index=False)

    print(f"Train edges : {len(train_df):,}")
    print(f"Test edges  : {len(test_df):,}")
    print(f"Test ratio  : {len(test_df)/len(edges):.1%}")

if __name__ == "__main__":
    split_edges("data/features/edges.csv", "data/features")