import pandas as pd
import os

def download_and_save():
    print("Downloading UCI Online Retail dataset...")

    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=352)
        # .data.original gives ALL columns including IDs
        df = dataset.data.original.copy()
        print("Downloaded via ucimlrepo API (full dataset).")

    except Exception as e:
        print(f"API failed ({e}), falling back to direct HTTP download...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
        print(f"Fetching from UCI directly (23MB, takes ~20s)...")
        df = pd.read_excel(url, engine="openpyxl")
        print("Downloaded via direct HTTP.")

    print(f"\nShape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df.head(3).to_string())
    print(f"\nMissing values:")
    print(df.isnull().sum())

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/retail_raw.csv", index=False)
    print(f"\nSaved → data/raw/retail_raw.csv")

if __name__ == "__main__":
    download_and_save()