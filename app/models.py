from pydantic import BaseModel


class ProductResult(BaseModel):
    product_id: int
    product_name: str | None = None
    description_en: str = ""
    description_ar: str = ""
    specifications: dict | str = ""
    generated_images: list[str] = []
    cost_usd: float = 0.0
    production_cost_usd: float = 0.0  # What it would cost with paid APIs
    status: str = "pending"  # pending, success, failed
    error: str | None = None


class BatchResult(BaseModel):
    total_products: int
    successful: int
    failed: int
    total_cost_usd: float
    cost_per_product_avg_usd: float
    production_cost_usd: float  # Estimated production cost with paid APIs
    production_cost_per_product_avg_usd: float
    excel_path: str
    zip_path: str
    products: list[ProductResult]
