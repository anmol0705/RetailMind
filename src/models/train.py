import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import pandas as pd
import numpy as np
import mlflow
import mlflow.pytorch
import yaml
import time
from torch_geometric.utils import to_undirected
from lightgcn import LightGCN


def load_config() -> dict:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cfg_path = os.path.join(root, "configs", "train_config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["train_path"] = os.path.join(root, cfg["train_path"])
    cfg["test_path"]  = os.path.join(root, cfg["test_path"])
    cfg["model_dir"]  = os.path.join(root, "models")
    return cfg


def load_graph(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
    src = torch.tensor(train_df["customer_idx"].values, dtype=torch.long)
    dst = torch.tensor(train_df["product_idx"].values,  dtype=torch.long)
    edge_index = to_undirected(torch.stack([src, dst], dim=0))
    return edge_index, train_df, test_df


def sample_negatives(pos_df: pd.DataFrame,
                     all_product_indices: np.ndarray) -> tuple:
    """
    Simple uniform random negative sampling.
    This is what worked. No popularity weighting.
    """
    purchased = pos_df.groupby("customer_idx")["product_idx"].apply(set).to_dict()

    users     = pos_df["customer_idx"].values.astype(np.int64)
    pos_items = pos_df["product_idx"].values.astype(np.int64)
    n         = len(users)

    rng = np.random.default_rng()

    # Sample 10 candidates per row in one vectorised call
    neg_candidates = rng.integers(
        low  = int(all_product_indices[0]),
        high = int(all_product_indices[-1]) + 1,
        size = (n, 10)
    )

    neg_items = np.empty(n, dtype=np.int64)
    fallback  = int(all_product_indices[0])

    for i in range(n):
        u      = users[i]
        bought = purchased.get(u, set())
        chosen = fallback
        for cand in neg_candidates[i]:
            if int(cand) not in bought:
                chosen = int(cand)
                break
        neg_items[i] = chosen

    return (torch.tensor(users,     dtype=torch.long),
            torch.tensor(pos_items, dtype=torch.long),
            torch.tensor(neg_items, dtype=torch.long))


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor,
             model: LightGCN, reg_weight: float) -> torch.Tensor:
    loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
    reg  =  reg_weight * model.embedding.weight.norm(2).pow(2) / 2
    return loss + reg


def evaluate(model: LightGCN, edge_index: torch.Tensor,
             test_df: pd.DataFrame, all_product_indices: torch.Tensor,
             top_k: int) -> dict:
    model.eval()
    with torch.no_grad():
        emb = model(edge_index)

    recalls, ndcgs = [], []
    grouped = test_df.groupby("customer_idx")["product_idx"].apply(list).to_dict()

    for user_idx, true_items in grouped.items():
        user_emb    = emb[user_idx]
        scores      = (emb[all_product_indices] * user_emb).sum(1)
        top_indices = scores.topk(top_k).indices.tolist()
        top_items   = all_product_indices[top_indices].tolist()

        true_set = set(true_items)
        hits     = [1 if p in true_set else 0 for p in top_items]

        recall = sum(hits) / min(len(true_set), top_k)
        recalls.append(recall)

        dcg  = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1 / np.log2(r + 2) for r in range(min(len(true_set), top_k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"recall@{top_k}": float(np.mean(recalls)),
        f"ndcg@{top_k}":   float(np.mean(ndcgs)),
    }


def train():
    cfg = load_config()
    print("Config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")

    edge_index, train_df, test_df = load_graph(cfg["train_path"], cfg["test_path"])

    n_customers         = cfg["num_customers"]
    n_products          = cfg["num_products"]
    num_nodes           = n_customers + n_products
    all_product_indices = torch.arange(n_customers, num_nodes, dtype=torch.long)

    # Sanity check — print a few edge values to confirm graph is correct
    print(f"\nEdge index shape : {edge_index.shape}")
    print(f"Edge index range : src [{edge_index[0].min()}, {edge_index[0].max()}]"
          f" dst [{edge_index[1].min()}, {edge_index[1].max()}]")
    print(f"Product idx range: [{int(all_product_indices[0])}, {int(all_product_indices[-1])}]")
    print(f"Train edges      : {len(train_df):,}")
    print(f"Test edges       : {len(test_df):,}")

    model     = LightGCN(num_nodes, cfg["embedding_dim"], cfg["num_layers"])
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nLightGCN | nodes={num_nodes} | dim={cfg['embedding_dim']} "
          f"| layers={cfg['num_layers']} | params={total_params:,}\n")

    os.makedirs(cfg["model_dir"], exist_ok=True)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mlflow.set_tracking_uri(f"file:///{root}/mlruns")
    mlflow.set_experiment("retailmind-lightgcn")

    recall_key    = f"recall@{cfg['top_k']}"
    ndcg_key      = f"ndcg@{cfg['top_k']}"
    recall_mlflow = f"recall_at_{cfg['top_k']}"
    ndcg_mlflow   = f"ndcg_at_{cfg['top_k']}"

    with mlflow.start_run():
        mlflow.log_params({
            "embedding_dim": cfg["embedding_dim"],
            "num_layers":    cfg["num_layers"],
            "epochs":        cfg["epochs"],
            "lr":            cfg["lr"],
            "reg_weight":    cfg["reg_weight"],
            "top_k":         cfg["top_k"],
            "num_nodes":     num_nodes,
        })

        best_recall  = 0.0
        best_pt_path = os.path.join(cfg["model_dir"], "lightgcn_best.pt")
        patience     = cfg.get("patience", 10)
        no_improve   = 0

        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            t0 = time.time()

            # Simple uniform negatives — no popularity weighting
            users, pos_items, neg_items = sample_negatives(
                train_df, all_product_indices.numpy()
            )

            pos_scores = model.predict(users, pos_items, edge_index)
            neg_scores = model.predict(users, neg_items, edge_index)
            loss       = bpr_loss(pos_scores, neg_scores, model, cfg["reg_weight"])

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            # NO scheduler — plain Adam with fixed lr

            if epoch % cfg["eval_every"] == 0:
                metrics  = evaluate(model, edge_index, test_df,
                                    all_product_indices, cfg["top_k"])
                loss_val = float(loss.detach())

                mlflow.log_metrics({
                    "train_loss":  loss_val,
                    recall_mlflow: metrics[recall_key],
                    ndcg_mlflow:   metrics[ndcg_key],
                }, step=epoch)

                print(f"Epoch {epoch:3d}/{cfg['epochs']}  "
                      f"loss={loss_val:.4f}  "
                      f"{recall_key}={metrics[recall_key]:.4f}  "
                      f"{ndcg_key}={metrics[ndcg_key]:.4f}  "
                      f"({time.time()-t0:.1f}s)")

                if metrics[recall_key] > best_recall:
                    best_recall = metrics[recall_key]
                    no_improve  = 0
                    torch.save(model.state_dict(), best_pt_path)
                    print(f"  ✓ best model saved  ({recall_key}={best_recall:.4f})")
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"\n  Early stopping at epoch {epoch} "
                              f"(no improvement for {patience} evals)")
                        break

        mlflow.log_artifact(best_pt_path)
        mlflow.pytorch.log_model(model, "lightgcn_model")
        print(f"\nDone. Best {recall_key}: {best_recall:.4f}")


if __name__ == "__main__":
    train()