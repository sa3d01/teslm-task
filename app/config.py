from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # API Keys
    GROQ_API_KEY: str = ""
    REPLICATE_API_TOKEN: str = ""

    # Model Configuration
    VISION_MODEL: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    TEXT_MODEL: str = "llama-3.3-70b-versatile"  # For English text tasks (retries, refinement)
    ARABIC_MODEL: str = "allam-2-7b"  # SDAIA's Arabic model — ideal for Saudi market
    IMAGE_GEN_SERVICE: str = "pollinations"  # pollinations (free) or replicate (paid)
    IMAGE_GEN_MODEL: str = "black-forest-labs/flux-kontext-pro"  # or flux-kontext-max ($0.08)

    # Processing
    MAX_CONCURRENT_PRODUCTS: int = 3
    OUTPUT_DIR: str = "output"

    # Cost estimation (USD per call) — all free for prototype
    GROQ_COST_PER_IMAGE: float = 0.00  # Free tier
    IMAGE_GEN_COST_PER_IMAGE: float = 0.00  # Pollinations = free
    BG_REMOVAL_COST_PER_IMAGE: float = 0.00  # rembg local = free

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
