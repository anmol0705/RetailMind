"""
app.py — FastAPI serving layer for RetailMind LightGCN recommendations.

Run with:
    uvicorn src.serving.app:app --reload --port 8000
"""

from __future__ import annotations
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.serving import model_loader
from src.serving.schemas import (
    RecommendRequest,
    BatchRecommendRequest,
    RecommendResponse,
    BatchRecommendResponse,
    HealthResponse,
    PopularProduct,
    ProductRecommendation,
)

# ── lifespan: load model once at startup ─────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_loader.load_all()
    yield


# ── app ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RetailMind Recommendation API",
    description="LightGCN-based product recommendations for retail customers",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"[{request.method}] {request.url.path}  {response.status_code}  ({elapsed_ms:.1f}ms)")
    return response


# ── helpers ───────────────────────────────────────────────────────────────────

def _resolve_customer(raw_id) -> str:
    return str(raw_id).strip()


def _build_response(customer_id: str, top_k: int) -> RecommendResponse:
    cid = _resolve_customer(customer_id)
    if not model_loader.is_valid_customer(cid):
        raise HTTPException(
            status_code=404,
            detail=f"Customer ID {cid} not found. Use GET /customers to see valid IDs.",
        )
    recs, inference_ms = model_loader.get_recommendations(cid, top_k)
    return RecommendResponse(
        customer_id=cid,
        recommendations=[ProductRecommendation(**r) for r in recs],
        model_version=model_loader.MODEL_VERSION,
        inference_time_ms=inference_ms,
    )


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model="lightgcn",
        num_customers=model_loader.NUM_CUSTOMERS,
        num_products=model_loader.NUM_PRODUCTS,
    )


@app.post("/recommend", response_model=RecommendResponse)
def recommend_post(body: RecommendRequest):
    return _build_response(body.customer_id, body.top_k)


@app.get("/recommend/{customer_id}", response_model=RecommendResponse)
def recommend_get(customer_id: str, top_k: int = 10):
    if top_k < 1 or top_k > 50:
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 50")
    return _build_response(customer_id, top_k)


@app.post("/recommend/batch", response_model=BatchRecommendResponse)
def recommend_batch(body: BatchRecommendRequest):
    results = []
    for cid in body.customer_ids:
        try:
            results.append(_build_response(cid, body.top_k))
        except HTTPException as e:
            results.append(
                RecommendResponse(
                    customer_id=_resolve_customer(cid),
                    recommendations=[],
                    model_version=model_loader.MODEL_VERSION,
                    inference_time_ms=0.0,
                )
            )
    return BatchRecommendResponse(
        results=results,
        model_version=model_loader.MODEL_VERSION,
    )


@app.get("/customers")
def list_customers():
    ids = model_loader.get_all_customer_ids()
    return {"count": len(ids), "customer_ids": ids}


@app.get("/products/popular")
def popular_products():
    return {"products": [PopularProduct(**p) for p in model_loader.get_popular_products()]}
