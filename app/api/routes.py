"""API routes for the product description generator."""

import asyncio
import shutil
import time
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import FileResponse

from app.config import get_settings
from app.models import ProductResult, BatchResult
from app.services.vision import analyze_product_image
from app.services.image_gen import (
    generate_image_variations,
    generate_premium_images,
    estimate_image_gen_cost,
    _remove_background,
    _create_white_bg_product,
    _isolate_main_product,
)
from app.services.excel import (
    extract_products_from_excel,
    create_enriched_excel,
    create_zip_from_output,
)

router = APIRouter()

FALLBACK_SCENE_PROMPTS = [
    "On a clean wooden table in a bright modern room with warm natural window light",
    "In a cozy home setting with soft ambient lighting and a blurred background",
    "On a white marble surface with soft diffused lighting and minimal background",
]


async def _preprocess_product_image(
    image_path: str,
    product_dir: Path,
) -> tuple[str, list[str]]:
    """Remove background, isolate main product, create white-bg version.

    Returns (clean_image_path, extra_image_paths).
    clean_image_path is the white-bg image for AI generators (or original on failure).
    extra_image_paths are the no-bg and white-bg images to include in output.
    """
    clean_image_path = image_path
    extra_images = []

    try:
        product_rgba = await asyncio.to_thread(_remove_background, image_path)

        # Isolate main product (handles collages and packaging)
        product_rgba, bg_ok = await asyncio.to_thread(
            _isolate_main_product, product_rgba, image_path
        )

        bg_path = product_dir / "no_background.png"
        product_rgba.save(str(bg_path))
        extra_images.append(str(bg_path))

        white_path = product_dir / "white_background.png"
        await asyncio.to_thread(_create_white_bg_product, product_rgba, white_path)
        extra_images.append(str(white_path))

        clean_image_path = str(white_path)
    except Exception as e:
        print(f"  BG removal/isolation failed: {e}")

    return clean_image_path, extra_images


async def process_single_product(
    product: dict,
    output_dir: str,
    premium: bool = False,
) -> dict:
    """Process a single product: analyze image + generate variations.

    Args:
        product: dict with product_id, image_path, product_name
        output_dir: base output directory for this batch
        premium: if True, use Replicate Kontext Pro for image generation
    """
    settings = get_settings()
    product_id = product["product_id"]
    image_path = product["image_path"]
    cost = 0.0

    try:
        # Step 1: Vision analysis
        print(f"[Product {product_id}] Analyzing image...")
        analysis = await analyze_product_image(image_path, product_name=product.get("product_name"))
        cost += settings.GROQ_COST_PER_IMAGE

        description_en = analysis.get("description_en", "")
        description_ar = analysis.get("description_ar", "")
        specifications = analysis.get("specifications", {})

        product_name = (
            product.get("product_name")
            or specifications.get("product_name", f"Product {product_id}")
        )

        # Step 2: Preprocess image (bg-removal + isolation)
        product_dir = Path(output_dir) / f"product_{product_id}"
        product_dir.mkdir(parents=True, exist_ok=True)

        print(f"  [Product {product_id}] Preprocessing image...")
        clean_image_path, extra_images = await _preprocess_product_image(
            image_path, product_dir
        )

        if premium:
            # Step 3a: Get scene prompts (with fallback)
            scene_prompts = analysis.get("scene_prompts", [])
            if not scene_prompts:
                scene_prompts = FALLBACK_SCENE_PROMPTS
                print(f"  [Product {product_id}] No scene prompts from vision — using fallbacks")
            while len(scene_prompts) < 3:
                scene_prompts.append(FALLBACK_SCENE_PROMPTS[len(scene_prompts) % 3])

            # Step 4a: Premium AI image generation
            print(f"[Product {product_id}] Generating premium images (Kontext Pro)...")
            generated_images = await generate_premium_images(
                image_path=clean_image_path,
                scene_prompts=scene_prompts,
                output_dir=output_dir,
                product_id=product_id,
            )
            cost += estimate_image_gen_cost(len(generated_images), premium=True)
        else:
            # Step 3b: Free image generation (Pollinations + compositing)
            print(f"[Product {product_id}] Generating image variations (free)...")
            generated_images = await generate_image_variations(
                image_path=image_path,
                specs=specifications,
                output_dir=output_dir,
                product_id=product_id,
            )
            cost += estimate_image_gen_cost(len(generated_images))

        # Add preprocessed images (no-bg, white-bg)
        generated_images.extend(extra_images)

        # Copy original image to output
        orig_dest = product_dir / "original.png"
        shutil.copy2(image_path, orig_dest)

        return {
            "product_id": product_id,
            "product_name": product_name,
            "description_en": description_en,
            "description_ar": description_ar,
            "specifications": specifications,
            "generated_images": [str(p) for p in generated_images],
            "cost_usd": cost,
            "production_cost_usd": cost,
            "status": "success",
            "error": None,
        }

    except Exception as e:
        print(f"[Product {product_id}] FAILED: {e}")
        return {
            "product_id": product_id,
            "product_name": product.get("product_name", f"Product {product_id}"),
            "description_en": "",
            "description_ar": "",
            "specifications": {},
            "generated_images": [],
            "cost_usd": cost,
            "production_cost_usd": 0.0,
            "status": "failed",
            "error": str(e),
        }


def _build_batch_response(
    results: list[dict],
    output_dir: Path,
    start_time: float,
) -> BatchResult:
    """Build the batch response, creating Excel and ZIP outputs."""
    excel_path = str(output_dir / "enriched_products.xlsx")
    create_enriched_excel(results, excel_path)

    zip_path = str(output_dir / "generated_images.zip")
    create_zip_from_output(str(output_dir), zip_path)

    total_cost = sum(r["cost_usd"] for r in results)
    total_prod_cost = sum(r["production_cost_usd"] for r in results)
    successful = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] == "failed")
    elapsed = time.time() - start_time
    print(f"Batch complete: {successful}/{len(results)} successful in {elapsed:.1f}s, cost: ${total_cost:.3f}")

    return BatchResult(
        total_products=len(results),
        successful=successful,
        failed=failed,
        total_cost_usd=round(total_cost, 4),
        cost_per_product_avg_usd=round(total_cost / max(len(results), 1), 4),
        production_cost_usd=round(total_prod_cost, 4),
        production_cost_per_product_avg_usd=round(total_prod_cost / max(len(results), 1), 4),
        excel_path=excel_path,
        zip_path=zip_path,
        products=[ProductResult(**r) for r in results],
    )


@router.post("/api/v1/batch/process", response_model=BatchResult)
async def batch_process_excel(file: UploadFile = File(...)):
    """Process an Excel file with FREE image generation (Pollinations + rembg compositing)."""
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Please upload an Excel file (.xlsx)")

    settings = get_settings()
    start_time = time.time()

    products = extract_products_from_excel(await file.read())
    if not products:
        raise HTTPException(status_code=400, detail="No products found in the Excel file")

    print(f"Found {len(products)} products to process")

    batch_id = f"batch_{int(time.time())}"
    output_dir = Path(settings.OUTPUT_DIR) / batch_id
    output_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_PRODUCTS)

    async def limited_process(product):
        async with semaphore:
            return await process_single_product(product, str(output_dir), premium=False)

    results = await asyncio.gather(*[limited_process(p) for p in products])

    return _build_batch_response(list(results), output_dir, start_time)


@router.post("/api/v1/batch/process-premium", response_model=BatchResult)
async def batch_process_premium(file: UploadFile = File(...), max_products: int = 3):
    """Process an Excel file with PREMIUM image generation (Replicate Flux Kontext Pro).

    Generates 3 professional AI-powered lifestyle scenes per product.
    Cost: ~$0.12 per product (3 images x $0.04 each).
    """
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Please upload an Excel file (.xlsx)")

    settings = get_settings()
    if not settings.REPLICATE_API_TOKEN:
        raise HTTPException(status_code=400, detail="REPLICATE_API_TOKEN not configured in .env")

    start_time = time.time()

    products = extract_products_from_excel(await file.read())
    if not products:
        raise HTTPException(status_code=400, detail="No products found in the Excel file")

    products = products[:max_products]
    print(f"Processing {len(products)} products with PREMIUM image generation")

    batch_id = f"premium_{int(time.time())}"
    output_dir = Path(settings.OUTPUT_DIR) / batch_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process with concurrency control
    semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_PRODUCTS)

    async def limited_process(product):
        async with semaphore:
            return await process_single_product(product, str(output_dir), premium=True)

    results = await asyncio.gather(*[limited_process(p) for p in products])

    return _build_batch_response(list(results), output_dir, start_time)


@router.get("/api/v1/batch/download/excel/{batch_id}")
async def download_enriched_excel(batch_id: str):
    """Download the enriched Excel file for a processed batch."""
    settings = get_settings()
    excel_path = Path(settings.OUTPUT_DIR) / batch_id / "enriched_products.xlsx"
    if not excel_path.exists():
        raise HTTPException(status_code=404, detail="Batch not found")
    return FileResponse(
        str(excel_path),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=f"enriched_products_{batch_id}.xlsx",
    )


@router.get("/api/v1/batch/download/images/{batch_id}")
async def download_generated_images(batch_id: str):
    """Download the ZIP file of generated images for a batch."""
    settings = get_settings()
    zip_path = Path(settings.OUTPUT_DIR) / batch_id / "generated_images.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Batch not found")
    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=f"generated_images_{batch_id}.zip",
    )


@router.get("/api/v1/health")
async def health_check():
    """Health check endpoint."""
    settings = get_settings()
    return {
        "status": "healthy",
        "vision_model": settings.VISION_MODEL,
        "arabic_model": settings.ARABIC_MODEL,
        "text_model": settings.TEXT_MODEL,
        "image_gen": "Pollinations.ai (FLUX) — FREE | Replicate Kontext Pro (premium)",
        "bg_removal": "rembg (local) — FREE",
        "groq_configured": bool(settings.GROQ_API_KEY),
        "replicate_configured": bool(settings.REPLICATE_API_TOKEN),
    }
