from __future__ import annotations
from typing import Union
from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    customer_id: Union[str, int]
    top_k: int = Field(default=10, ge=1, le=50)


class BatchRecommendRequest(BaseModel):
    customer_ids: list[Union[str, int]]
    top_k: int = Field(default=10, ge=1, le=50)


class ProductRecommendation(BaseModel):
    rank: int
    product_id: str
    product_name: str
    price: float
    score: float


class RecommendResponse(BaseModel):
    customer_id: str
    recommendations: list[ProductRecommendation]
    model_version: str
    inference_time_ms: float


class BatchRecommendResponse(BaseModel):
    results: list[RecommendResponse]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model: str
    num_customers: int
    num_products: int


class PopularProduct(BaseModel):
    rank: int
    product_id: str
    product_name: str
    price: float
    purchase_count: int
