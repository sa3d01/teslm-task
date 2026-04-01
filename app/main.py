"""AI Product Description & Specification Generator — FastAPI Application."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings

app = FastAPI(
    title="AI Product Description Generator",
    description=(
        "Generates comprehensive product descriptions, specifications, "
        "and image variations from product images using AI. "
        "Built for Saudi e-commerce — supports Arabic and English."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.on_event("startup")
async def startup():
    settings = get_settings()
    print("=" * 60)
    print("  AI Product Description Generator")
    print("=" * 60)
    print(f"  Vision Model:  {settings.VISION_MODEL}")
    print(f"  Image Gen:     Pollinations.ai (free) | {settings.IMAGE_GEN_MODEL.split('/')[-1]} (premium)")
    print(f"  BG Removal:    rembg (local) — FREE")
    print(f"  Groq API:      {'Configured' if settings.GROQ_API_KEY else 'Missing'}")
    print(f"  Replicate:     {'Configured' if settings.REPLICATE_API_TOKEN else 'Not set (premium unavailable)'}")
    print("=" * 60)
