import pandas as pd
import numpy as np
import os

def clean_and_preprocess(input_path: str, output_dir: str):
    print("Loading data...")
    df = pd.read_csv(input_path)
    print(f"Raw rows: {len(df)}")

    # Step 1: Drop rows with no CustomerID — no user = no graph edge
    df = df.dropna(subset=["CustomerID"])
    print(f"After dropping null CustomerID: {len(df)}")

    # Step 2: Drop cancellations (InvoiceNo starts with 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    print(f"After removing cancellations: {len(df)}")

    # Step 3: Drop bad quantities and prices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    print(f"After removing invalid qty/price: {len(df)}")

    # Step 4: Drop non-product StockCodes (POST, DOT, BANK, AMAZONFEE etc.)
    df = df[df["StockCode"].astype(str).str.match(r"^\d{5}")]
    print(f"After removing non-product StockCodes: {len(df)}")

    # Step 5: Clean up types
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()

    # Step 6: Rename columns to clean snake_case
    df = df.rename(columns={
        "InvoiceNo":   "invoice_id",
        "StockCode":   "product_id",
        "Description": "product_name",
        "Quantity":    "quantity",
        "InvoiceDate": "date",
        "UnitPrice":   "price",
        "CustomerID":  "customer_id",
        "Country":     "country",
    })

    # Step 7: Keep UK only — largest segment, cleanest data
    df_uk = df[df["country"] == "United Kingdom"]
    print(f"After keeping UK only: {len(df_uk)}")

    # ── Build interaction table ──────────────────────────────────────────────
    # Each unique (customer_id, product_id) pair = one node pair in the graph
    # purchase_count = edge weight (how many times they bought it)
    interactions = (
        df_uk
        .groupby(["customer_id", "product_id"])
        .agg(
            purchase_count=("quantity", "count"),
            total_spent=("price", lambda x: (x * df_uk.loc[x.index, "quantity"]).sum()),
            product_name=("product_name", "first"),
            price=("price", "mean"),
        )
        .reset_index()
    )

    # ── Build integer index maps ─────────────────────────────────────────────
    # GNN needs integer node IDs, not strings
    # IMPORTANT: products get IDs *after* all customer IDs (bipartite graph)
    customers = sorted(interactions["customer_id"].unique())
    products  = sorted(interactions["product_id"].unique())

    customer_map = {c: i              for i, c in enumerate(customers)}
    product_map  = {p: i + len(customers) for i, p in enumerate(products)}

    interactions["customer_idx"] = interactions["customer_id"].map(customer_map)
    interactions["product_idx"]  = interactions["product_id"].map(product_map)

    # ── Stats ────────────────────────────────────────────────────────────────
    n_customers = len(customers)
    n_products  = len(products)
    n_edges     = len(interactions)
    sparsity    = 1 - (n_edges / (n_customers * n_products))

    print(f"\n{'='*40}")
    print(f"Unique customers : {n_customers}")
    print(f"Unique products  : {n_products}")
    print(f"Total edges      : {n_edges}")
    print(f"Total nodes      : {n_customers + n_products}")
    print(f"Graph sparsity   : {sparsity:.4%}")
    print(f"Avg products/customer: {interactions.groupby('customer_idx').size().mean():.1f}")
    print(f"Avg customers/product: {interactions.groupby('product_idx').size().mean():.1f}")
    print(f"{'='*40}\n")

    # ── Save outputs ─────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Edge list — this is the graph input to LightGCN
    interactions[["customer_idx", "product_idx", "purchase_count"]].to_csv(
        f"{output_dir}/edges.csv", index=False
    )

    # Lookup maps — needed at serve time to go from index → human-readable name
    pd.DataFrame(list(customer_map.items()), columns=["customer_id", "idx"])\
      .to_csv(f"{output_dir}/customer_map.csv", index=False)
    pd.DataFrame(list(product_map.items()), columns=["product_id", "idx"])\
      .to_csv(f"{output_dir}/product_map.csv", index=False)

    # Product metadata — for showing names/prices in recommendations
    interactions[["product_id", "product_name", "price"]]\
      .drop_duplicates(subset="product_id")\
      .to_csv(f"{output_dir}/product_meta.csv", index=False)

    # Full cleaned transactions — for drift monitoring later
    df_uk.to_csv("data/processed/retail_clean.csv", index=False)

    print(f"Saved files:")
    print(f"  data/processed/retail_clean.csv")
    print(f"  {output_dir}/edges.csv")
    print(f"  {output_dir}/customer_map.csv")
    print(f"  {output_dir}/product_map.csv")
    print(f"  {output_dir}/product_meta.csv")

if __name__ == "__main__":
    clean_and_preprocess("data/raw/retail_raw.csv", "data/features")