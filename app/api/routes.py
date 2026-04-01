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
    _create_white_bg_product_async,
    _isolate_main_product,
    _detect_and_crop_collage,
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

# Phase 2 Fix 2.2: Category → appropriate scene contexts
# All scenes are surface-based (no hand-holding/interaction) to preserve product scale and fidelity.
CATEGORY_SCENE_MAP = {
    "children": [
        "On a bright colorful kids' desk with crayons, stickers and coloring books",
        "On a soft play mat in a cheerful children's room with toys nearby",
        "On a small wooden kids' table next to coloring books and building blocks",
    ],
    "cleaning": [
        "Leaning against a clean glass shower door in a modern white bathroom",
        "Hanging from a wall hook in a tidy white bathroom next to folded towels",
        "Resting against a bright window sill in a clean modern bathroom",
    ],
    "kitchen": [
        "On a sunlit kitchen counter next to fresh herbs and a wooden cutting board",
        "On a clean white marble surface with soft lighting and a small green plant",
        "On a warm wooden dining table with a linen napkin and ceramic plate",
    ],
    "pet": [
        "On a cozy living room floor next to a pet bed and soft blanket",
        "On a clean white shelf in a modern pet-friendly home",
        "On a warm wooden floor beside a food bowl and pet toys",
    ],
    "storage": [
        "On a modern organized shelf in a bright minimalist living room",
        "Inside a tidy closet with folded items and soft lighting",
        "On a wooden console table in an organized entryway",
    ],
    "bathroom": [
        "On a clean bathroom counter next to folded white towels",
        "On a modern shower shelf with soap and a small plant",
        "On a bright window sill in a clean white bathroom",
    ],
    "office": [
        "On a clean modern desk with a laptop and coffee mug",
        "On a minimalist wooden desk beside a notebook and pen",
        "On a bright office shelf with books and a small plant",
    ],
}

# Keywords that map to categories
CATEGORY_KEYWORDS = {
    "children": ["kid", "child", "children", "toy", "baby", "school", "tablet", "drawing", "coloring", "pencil", "crayon", "writing tablet", "lcd"],
    "cleaning": ["clean", "wiper", "squeegee", "mop", "broom", "brush", "sponge", "glass cleaner", "window"],
    "kitchen": ["kitchen", "food", "cook", "rice", "lunch", "bowl", "pot", "frother", "container", "dinner", "plate", "cup", "utensil", "spoon", "fork"],
    "pet": ["pet", "dog", "cat", "feeder", "animal", "puppy", "kitten"],
    "storage": ["storage", "basket", "organiz", "box", "bin", "shelf", "container"],
    "bathroom": ["bath", "shower", "toilet", "towel"],
    "office": ["office", "desk", "stationery", "pen", "notebook", "stapler"],
}


def _detect_product_category(specs: dict) -> str | None:
    """Detect product category from specifications. Picks the best-matching category."""
    name = specs.get("product_name", "").lower()
    category = specs.get("category", "").lower()
    search_text = f"{name} {category}"

    # Score each category by number of keyword matches — pick the best
    best_cat = None
    best_score = 0
    for cat, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in search_text)
        if score > best_score:
            best_score = score
            best_cat = cat
    return best_cat


def _filter_scene_prompts(
    scene_prompts: list[str],
    specs: dict,
) -> list[str]:
    """Replace scene prompts that don't match the product's category.

    Also strips hand-interaction prompts (holding, using, reaching) from all scenes
    because they cause Kontext to distort product scale and fidelity.
    """
    category = _detect_product_category(specs)
    if not category or category not in CATEGORY_SCENE_MAP:
        # Even without a category match, filter out hand-interaction prompts
        return [_replace_interaction_prompt(p) for p in scene_prompts]

    category_scenes = CATEGORY_SCENE_MAP[category]

    # Categories where the vision model's generic scenes are almost always wrong
    FULL_REPLACE_CATEGORIES = {"children", "cleaning"}

    if category in FULL_REPLACE_CATEGORIES:
        print(f"    Replacing all scenes for '{category}' product with category-appropriate scenes")
        return category_scenes[:len(scene_prompts)]

    # For other categories, only replace obvious mismatches
    filtered = []
    for i, prompt in enumerate(scene_prompts):
        prompt_lower = prompt.lower()
        mismatch = False

        if category == "pet":
            if any(w in prompt_lower for w in ["office", "pencil", "stationery", "desk lamp"]):
                mismatch = True
        elif category == "kitchen":
            if any(w in prompt_lower for w in ["pet", "dog", "cat", "toy", "playroom"]):
                mismatch = True

        if mismatch:
            replacement = category_scenes[i % len(category_scenes)]
            print(f"    Scene {i+1} mismatch for '{category}' product — replacing")
            filtered.append(replacement)
        else:
            # Filter hand-interaction from vision-model prompts
            filtered.append(_replace_interaction_prompt(prompt))

    return filtered


# Patterns that indicate hand/body interaction — causes scale distortion in Kontext
_INTERACTION_PATTERNS = [
    "hand holding", "hand using", "hand reaching", "hand adjusting",
    "hand gripping", "hand grasping", "hand placing", "hand touching",
    "man's hand", "child's hand", "person holding", "someone holding",
    "holding it", "reaching for", "reaching into",
]


def _replace_interaction_prompt(prompt: str) -> str:
    """Replace hand-interaction prompts with surface-based alternatives."""
    prompt_lower = prompt.lower()
    if any(pattern in prompt_lower for pattern in _INTERACTION_PATTERNS):
        # Replace with a neutral surface-based scene
        return "On a clean wooden table in a bright modern room with warm natural window light"
    return prompt


def _add_scale_hints(
    scene_prompts: list[str],
    specs: dict,
) -> list[str]:
    """Phase 2 Fix 2.1: Add product dimensions to scene prompts for scale awareness."""
    dims = specs.get("estimated_dimensions", "")
    if not dims:
        return scene_prompts

    dims_lower = str(dims).lower()
    import re

    # Extract all numbers from the dimension string
    # Handle formats: "22cm", "22 cm", "22 x 15 x 1.5 cm", "8.5 inches", "220mm"
    all_numbers = re.findall(r"(\d+(?:\.\d+)?)", dims_lower)
    if not all_numbers:
        return scene_prompts

    max_dim = max(float(n) for n in all_numbers)

    # Convert units to cm
    if "mm" in dims_lower:
        max_dim /= 10
    elif "inch" in dims_lower or "in " in dims_lower or dims_lower.endswith("in") or '"' in dims:
        max_dim *= 2.54

    # Classify size
    if max_dim < 10:
        size_hint = f"small handheld item, approximately {max_dim:.0f}cm"
    elif max_dim < 25:
        size_hint = f"medium-sized item, approximately {max_dim:.0f}cm"
    elif max_dim < 50:
        size_hint = f"large item, approximately {max_dim:.0f}cm"
    else:
        size_hint = f"large item, approximately {max_dim:.0f}cm"

    return [f"{p} (product is a {size_hint})" for p in scene_prompts]


async def _preprocess_product_image(
    image_path: str,
    product_dir: Path,
    premium: bool = False,
) -> tuple[str, list[str], bool]:
    """Full preprocessing pipeline: collage detection → bg removal → isolation → upscale.

    Returns (clean_image_path, extra_image_paths, bg_removal_succeeded).
    """
    clean_image_path = image_path
    extra_images = []
    bg_ok = True

    try:
        # P0 Fix 1.2: Detect collage BEFORE rembg — crop to single product
        effective_path = image_path
        cropped_path = await asyncio.to_thread(_detect_and_crop_collage, image_path)
        if cropped_path:
            effective_path = cropped_path

        # Background removal
        product_rgba = await asyncio.to_thread(_remove_background, effective_path)

        # Isolate main product (handles remaining multi-object cases)
        product_rgba, bg_ok = await asyncio.to_thread(
            _isolate_main_product, product_rgba, effective_path
        )

        # Guard: if isolation produced a tiny result (rembg stripped the product),
        # fall back to the effective image (collage-cropped or original) as RGBA
        bbox = product_rgba.getbbox()
        if bbox:
            iso_w, iso_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            from PIL import Image as _PILImage
            eff_img = _PILImage.open(effective_path)
            eff_w, eff_h = eff_img.size
            # If isolated product is <15% of input area OR <50% in either dimension,
            # rembg destroyed part of the product (e.g., white handle on white bg)
            area_too_small = (iso_w * iso_h) < (eff_w * eff_h) * 0.15
            dim_truncated = (iso_h / eff_h) < 0.50 or (iso_w / eff_w) < 0.50
            if area_too_small or dim_truncated:
                reason = "area" if area_too_small else "dimension"
                print(f"    Isolation too aggressive ({iso_w}x{iso_h} from {eff_w}x{eff_h}, {reason}) — using input image")
                product_rgba = eff_img.convert("RGBA")

        bg_path = product_dir / "no_background.png"
        product_rgba.save(str(bg_path))
        extra_images.append(str(bg_path))

        # P0 Fix 1.3: Packaging fallback — if bg_ok is False, the product is
        # still in packaging. For premium mode, we'll handle this in
        # process_single_product by using the original image with adjusted prompts.

        # P0 Fix 4.1: AI upscaling for premium mode (small products)
        white_path = product_dir / "white_background.png"
        if premium:
            await _create_white_bg_product_async(product_rgba, white_path, use_ai_upscale=True)
        else:
            await asyncio.to_thread(_create_white_bg_product, product_rgba, white_path)
        extra_images.append(str(white_path))

        clean_image_path = str(white_path)

        # Clean up temp cropped file
        if cropped_path:
            try:
                import os
                os.remove(cropped_path)
            except OSError:
                pass

    except Exception as e:
        print(f"  BG removal/isolation failed: {e}")

    return clean_image_path, extra_images, bg_ok


async def process_single_product(
    product: dict,
    output_dir: str,
    premium: bool = False,
) -> dict:
    """Process a single product: analyze image + generate variations.

    Args:
        product: dict with product_id, image_path, product_name
        output_dir: base output directory for this batch
        premium: if True, use Replicate Flux Kontext for image generation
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
        clean_image_path, extra_images, bg_ok = await _preprocess_product_image(
            image_path, product_dir, premium=premium
        )

        if premium:
            # P0 Fix 1.3: If packaging detected, use original image for Kontext
            if not bg_ok:
                print(f"  [Product {product_id}] Packaging detected — using original image for scene generation")
                clean_image_path = image_path

            # Create a properly-scaled scene input for Kontext.
            # Match the canvas aspect ratio to the product to avoid wasting space
            # (e.g., a tall squeegee on a square canvas becomes a tiny strip).
            from PIL import Image as _PILImage
            scene_input_path = product_dir / "scene_input.png"

            # Get actual product dimensions from the RGBA (no_background) image,
            # not from white_background (which is always 1024x1024).
            nobg_path = product_dir / "no_background.png"
            if nobg_path.exists():
                nobg_img = _PILImage.open(str(nobg_path))
                bbox = nobg_img.getbbox()
                if bbox:
                    pw = bbox[2] - bbox[0]
                    ph = bbox[3] - bbox[1]
                else:
                    pw, ph = nobg_img.size
            else:
                orig_img = _PILImage.open(image_path)
                pw, ph = orig_img.size
            ratio = pw / ph if ph > 0 else 1.0

            # Choose Kontext aspect ratio that best fits the product
            if ratio > 1.3:
                canvas_w, canvas_h = 1024, 768
                kontext_aspect = "4:3"
            elif ratio < 0.77:
                canvas_w, canvas_h = 768, 1024
                kontext_aspect = "3:4"
            else:
                canvas_w, canvas_h = 1024, 1024
                kontext_aspect = "1:1"

            scene_canvas = _PILImage.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
            # Scale product by area coverage (~35% of canvas) for natural visual presence.
            import math
            canvas_area = canvas_w * canvas_h
            target_area = canvas_area * 0.35
            scale_factor = math.sqrt(target_area / (pw * ph))
            tw = int(pw * scale_factor)
            th = int(ph * scale_factor)
            # Clamp so product doesn't exceed 65% of either canvas dimension
            max_w = int(canvas_w * 0.65)
            max_h = int(canvas_h * 0.65)
            if tw > max_w:
                scale_factor = max_w / pw
                tw = max_w
                th = int(ph * scale_factor)
            if th > max_h:
                scale_factor = max_h / ph
                th = max_h
                tw = int(pw * scale_factor)
            # Crop the actual product from the RGBA image and paste at correct size.
            # Using white_background.png would shrink the product further since the
            # product only occupies ~80% of that 1024x1024 image.
            if nobg_path.exists() and bbox:
                product_crop = nobg_img.crop(bbox)
                product_crop = product_crop.resize((tw, th), _PILImage.LANCZOS)
                x = (canvas_w - tw) // 2
                y = (canvas_h - th) // 2
                scene_canvas.paste(product_crop, (x, y), product_crop)
            else:
                wb_img = _PILImage.open(clean_image_path)
                wb_img = wb_img.resize((tw, th), _PILImage.LANCZOS)
                x = (canvas_w - wb_img.width) // 2
                y = (canvas_h - wb_img.height) // 2
                scene_canvas.paste(wb_img, (x, y))
            scene_canvas.save(str(scene_input_path), quality=95)
            scene_image_path = str(scene_input_path)

            # Step 3a: Get scene prompts (with fallback)
            scene_prompts = analysis.get("scene_prompts", [])
            if not scene_prompts:
                scene_prompts = FALLBACK_SCENE_PROMPTS
                print(f"  [Product {product_id}] No scene prompts from vision — using fallbacks")
            while len(scene_prompts) < 3:
                scene_prompts.append(FALLBACK_SCENE_PROMPTS[len(scene_prompts) % 3])

            # Phase 2 Fix 2.2: Filter mismatched scene prompts
            scene_prompts = _filter_scene_prompts(scene_prompts, specifications)

            # Phase 2 Fix 2.1: Scale is controlled by scene_input canvas sizing (40%)
            # Text-based scale hints removed — they caused text burn in Flux

            # Step 4a: Premium AI image generation
            model_label = settings.IMAGE_GEN_MODEL.split("/")[-1].replace("flux-", "").title()
            print(f"[Product {product_id}] Generating premium images ({model_label})...")
            generated_images = await generate_premium_images(
                image_path=scene_image_path,
                scene_prompts=scene_prompts,
                output_dir=output_dir,
                product_id=product_id,
                aspect_ratio=kontext_aspect,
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
    """Process an Excel file with PREMIUM image generation (Replicate Flux Kontext).

    Generates 3 professional AI-powered lifestyle scenes per product.
    Cost depends on configured model (~$0.24/product for Kontext Max, ~$0.12 for Pro).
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
        "image_gen": f"Pollinations.ai (free) | {settings.IMAGE_GEN_MODEL.split('/')[-1]} (premium)",
        "bg_removal": "rembg (local) — FREE",
        "groq_configured": bool(settings.GROQ_API_KEY),
        "replicate_configured": bool(settings.REPLICATE_API_TOKEN),
    }
