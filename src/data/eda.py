import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/retail_clean.csv")
edges = pd.read_csv("data/features/edges.csv")

print("=== Dataset overview ===")
print(f"Transactions: {len(df)}")
print(f"Unique customers: {df['customer_id'].nunique()}")
print(f"Unique products: {df['product_id'].nunique()}")
print(f"Date range: {df['date'].min()} → {df['date'].max()}")

print("\n=== Graph stats ===")
print(f"Edges (unique customer-product pairs): {len(edges)}")
avg_products = edges.groupby("customer_idx").size().mean()
print(f"Average products per customer: {avg_products:.1f}")
avg_customers = edges.groupby("product_idx").size().mean()
print(f"Average customers per product: {avg_customers:.1f}")

print("\n=== Top 10 products by unique buyers ===")
meta = pd.read_csv("data/features/product_meta.csv")
top = edges.groupby("product_idx")["customer_idx"].count()\
           .reset_index().sort_values("customer_idx", ascending=False).head(10)
# join with meta to get names
product_map = pd.read_csv("data/features/product_map.csv")
product_map = product_map.rename(columns={"idx": "product_idx"})
top = top.merge(product_map, on="product_idx").merge(meta, on="product_id")
print(top[["product_name", "customer_idx"]].rename(columns={"customer_idx": "unique_buyers"}))