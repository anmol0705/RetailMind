"""
model_loader.py — loads LightGCN model and all lookup data once at startup.
Everything is cached in module-level state; no reloading per request.
"""

from __future__ import annotations
import sys
import time
from pathlib import Path

import torch
import pandas as pd

# Make sure project src is importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from lightgcn import LightGCN  # noqa: E402

# ── constants ────────────────────────────────────────────────────────────────
NUM_CUSTOMERS = 3916
NUM_PRODUCTS  = 3639
NUM_NODES     = NUM_CUSTOMERS + NUM_PRODUCTS
EMBEDDING_DIM = 64
NUM_LAYERS    = 3
MODEL_VERSION = "lightgcn_best"

# ── paths ────────────────────────────────────────────────────────────────────
MODEL_PATH        = PROJECT_ROOT / "models"  / "lightgcn_best.pt"
CUSTOMER_MAP_PATH = PROJECT_ROOT / "data" / "features" / "customer_map.csv"
PRODUCT_MAP_PATH  = PROJECT_ROOT / "data" / "features" / "product_map.csv"
PRODUCT_META_PATH = PROJECT_ROOT / "data" / "features" / "product_meta.csv"
TRAIN_EDGES_PATH  = PROJECT_ROOT / "data" / "features" / "train_edges.csv"
EDGES_PATH        = PROJECT_ROOT / "data" / "features" / "edges.csv"

# ── module-level cache (populated by load_all) ───────────────────────────────
_model:               LightGCN | None          = None
_edge_index:          torch.Tensor | None      = None
_all_product_indices: torch.Tensor | None      = None
_customer_to_idx:     dict[str, int]           = {}   # "17850" -> node idx
_idx_to_product:      dict[int, str]           = {}   # node idx -> product_id str
_product_meta:        dict[str, dict]          = {}   # product_id -> {name, price}
_popular_products:    list[dict]               = []
_all_customer_ids:    list[str]                = []


def load_all() -> None:
    """Load model + all data into module cache. Call once at app startup."""
    global _model, _edge_index, _all_product_indices
    global _customer_to_idx, _idx_to_product, _product_meta
    global _popular_products, _all_customer_ids

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Run Phase 2 training first: python src/models/train.py"
        )

    print("[model_loader] Loading LightGCN model weights …")
    t0 = time.time()
    _model = LightGCN(NUM_NODES, EMBEDDING_DIM, NUM_LAYERS)
    _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    _model.eval()
    print(f"[model_loader] Model loaded in {time.time() - t0:.2f}s")

    # customer_map.csv: customer_id, idx
    cust_df = pd.read_csv(CUSTOMER_MAP_PATH, dtype={"customer_id": str, "idx": int})
    _customer_to_idx = dict(zip(cust_df["customer_id"], cust_df["idx"]))
    _all_customer_ids = sorted(_customer_to_idx.keys())

    # product_map.csv: product_id, idx
    prod_df = pd.read_csv(PRODUCT_MAP_PATH, dtype={"product_id": str, "idx": int})
    _idx_to_product = dict(zip(prod_df["idx"], prod_df["product_id"]))

    # product_meta.csv: product_id, product_name, price
    meta_df = pd.read_csv(PRODUCT_META_PATH, dtype={"product_id": str})
    for _, row in meta_df.iterrows():
        _product_meta[str(row["product_id"])] = {
            "product_name": str(row["product_name"]),
            "price": float(row["price"]),
        }

    # Build edge_index from train_edges (undirected)
    from torch_geometric.utils import to_undirected
    train_df = pd.read_csv(TRAIN_EDGES_PATH)
    src = torch.tensor(train_df["customer_idx"].values, dtype=torch.long)
    dst = torch.tensor(train_df["product_idx"].values,  dtype=torch.long)
    _edge_index = to_undirected(torch.stack([src, dst], dim=0))

    # All product node indices
    _all_product_indices = torch.arange(NUM_CUSTOMERS, NUM_NODES, dtype=torch.long)

    # Popular products from full edges.csv
    edges_df = pd.read_csv(EDGES_PATH)
    pop = (
        edges_df.groupby("product_idx")["purchase_count"]
        .sum()
        .reset_index()
        .sort_values("purchase_count", ascending=False)
        .head(20)
    )
    for rank, (_, row) in enumerate(pop.iterrows(), start=1):
        pid = _idx_to_product.get(int(row["product_idx"]), "unknown")
        meta = _product_meta.get(pid, {"product_name": "unknown", "price": 0.0})
        _popular_products.append({
            "rank": rank,
            "product_id": pid,
            "product_name": meta["product_name"],
            "price": meta["price"],
            "purchase_count": int(row["purchase_count"]),
        })

    print(f"[model_loader] Ready — {len(_all_customer_ids):,} customers, "
          f"{len(_idx_to_product):,} products, "
          f"{_edge_index.shape[1]:,} edges")


def get_recommendations(customer_id: str, top_k: int = 10) -> tuple[list[dict], float]:
    """
    Return (list_of_recommendation_dicts, inference_time_ms).
    Raises KeyError if customer_id not found.
    """
    if customer_id not in _customer_to_idx:
        raise KeyError(customer_id)

    user_idx = _customer_to_idx[customer_id]

    t0 = time.perf_counter()
    with torch.no_grad():
        emb    = _model(_edge_index)
        scores = (emb[_all_product_indices] * emb[user_idx]).sum(dim=1)
        top_k_clamped = min(top_k, len(_all_product_indices))
        topk   = scores.topk(top_k_clamped)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    for rank, (idx_pos, score_val) in enumerate(
        zip(topk.indices.tolist(), topk.values.tolist()), start=1
    ):
        node_idx   = int(_all_product_indices[idx_pos])
        product_id = _idx_to_product.get(node_idx, "unknown")
        meta       = _product_meta.get(product_id, {"product_name": "unknown", "price": 0.0})
        results.append({
            "rank":         rank,
            "product_id":   product_id,
            "product_name": meta["product_name"],
            "price":        meta["price"],
            "score":        round(float(score_val), 4),
        })

    return results, round(inference_ms, 2)


def is_valid_customer(customer_id: str) -> bool:
    return customer_id in _customer_to_idx


def get_all_customer_ids() -> list[str]:
    return _all_customer_ids


def get_popular_products() -> list[dict]:
    return _popular_products
