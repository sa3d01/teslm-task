"""Image generation service: Creates product image variations.

Two modes:
1. FREE (prototype): Pollinations.ai backgrounds + rembg + Pillow compositing
2. PREMIUM (production demo): Replicate Flux Kontext — AI-powered scene generation
   that takes the real product image as input and generates professional lifestyle scenes
   with matched lighting, shadows, and perspective.
"""

import asyncio
import io
import os
import re
import urllib.parse
import httpx
from pathlib import Path
from PIL import Image, ImageFilter

from app.config import get_settings

# Prompts generate ONLY the background scene — no product mentioned
LIFESTYLE_BG_PROMPT = """A beautiful, modern {scene}, empty surface in the center foreground ready for product placement.
Clean, well-lit environment with soft natural lighting. Professional studio photography background,
blurred background bokeh, 8k resolution, photorealistic. No products, no objects on the center surface."""

PERSON_HOLDING_PROMPT = """Professional lifestyle photograph of a product placed in a modern {scene},
as if ready to be used. No people, no hands, no faces — product only in its natural context.
Commercial advertising photography, natural lighting, high quality, 8k, photorealistic."""

POLLINATIONS_URL = "https://image.pollinations.ai/prompt/{prompt}?width=1024&height=1024&model=flux&nologo=true&seed={seed}"


def _get_scene_for_product(specs: dict) -> tuple[str, str]:
    """Determine appropriate scene based on product category."""
    category = specs.get("category", "").lower()
    name = specs.get("product_name", "").lower()

    if any(k in category + name for k in ["kitchen", "food", "cook", "rice", "lunch", "bowl", "pot", "frother"]):
        return "kitchen", "bright modern kitchen with marble countertop"
    if any(k in category + name for k in ["kid", "child", "toy", "tablet", "pencil", "school"]):
        return "playroom", "bright colorful children's room with wooden desk"
    if any(k in category + name for k in ["storage", "container", "basket", "organiz"]):
        return "home", "modern organized living room with wooden shelf"
    if any(k in category + name for k in ["clean", "wiper", "glass"]):
        return "home", "bright modern bathroom with clean surfaces"
    return "home", "clean modern living room with light wood table"


def _validate_output_image(output_path: Path) -> bool:
    """Validate that a generated image is not blank/empty/corrupted or has text burn."""
    import numpy as np

    try:
        img = Image.open(str(output_path))
        # Check dimensions — should be reasonable
        if img.width < 256 or img.height < 256:
            print(f"    Validation failed: image too small ({img.width}x{img.height})")
            return False

        arr = np.array(img.convert("RGB")).astype(float)
        # Check color variance — blank/white images have very low std dev
        std_dev = arr.std()
        if std_dev < 15:
            print(f"    Validation failed: image appears blank (std_dev={std_dev:.1f})")
            return False

        # Check if image is almost entirely one color (monochrome)
        channel_stds = [arr[:, :, c].std() for c in range(3)]
        if all(s < 10 for s in channel_stds):
            print(f"    Validation failed: image is monochrome (channel stds={[f'{s:.1f}' for s in channel_stds]})")
            return False

        # Text burn detection: high-contrast thin features concentrated in specific areas.
        # Text burn creates many small high-contrast edges. Convert to grayscale,
        # compute edge density using Sobel-like difference, and flag if excessive.
        gray = np.mean(arr, axis=2)
        # Horizontal and vertical gradients
        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))
        # Count sharp edge pixels (gradient > 40)
        edge_thresh = 40
        edge_pixels_x = np.count_nonzero(dx > edge_thresh)
        edge_pixels_y = np.count_nonzero(dy > edge_thresh)
        total_pixels = gray.shape[0] * gray.shape[1]
        edge_ratio = (edge_pixels_x + edge_pixels_y) / (2 * total_pixels)
        # Natural photos: 0.1-0.8% sharp edges; text-heavy images: 1.8%+
        if edge_ratio > 0.015:
            print(f"    Validation failed: likely text burn (edge_ratio={edge_ratio:.2%})")
            return False

        return True
    except Exception as e:
        print(f"    Validation error: {e}")
        return False


async def _generate_with_replicate(
    image_path: str,
    prompt: str,
    output_path: Path,
    aspect_ratio: str = "1:1",
) -> str | None:
    """Generate a professional scene image using Replicate Flux Kontext.

    Takes the real product image as input — the AI generates the scene around it
    with matched lighting, shadows, and perspective. Model is configurable via
    IMAGE_GEN_MODEL setting (Pro or Max). Validates output and retries on failure.
    """
    settings = get_settings()
    os.environ["REPLICATE_API_TOKEN"] = settings.REPLICATE_API_TOKEN

    for attempt in range(2):
        try:
            import replicate
            current_prompt = prompt
            if attempt == 1:
                # Retry with a completely different neutral scene instead of rephrasing.
                # The original prompt likely caused the failure (text burn, blank output).
                import hashlib
                idx = int(hashlib.md5(prompt.encode()).hexdigest(), 16) % len(RETRY_SCENE_PROMPTS)
                fallback = RETRY_SCENE_PROMPTS[idx]
                current_prompt = _sanitize_scene_prompt(fallback)
                print(f"    Retrying with fallback scene: {current_prompt}")

            with open(image_path, "rb") as f:
                output = await asyncio.to_thread(
                    replicate.run,
                    settings.IMAGE_GEN_MODEL,
                    input={
                        "prompt": current_prompt,
                        "input_image": f,
                        "aspect_ratio": aspect_ratio,
                        "output_format": "png",
                        "safety_tolerance": 5,
                    },
                )

            # output is a FileOutput URL — download the image
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                resp = await client.get(str(output))
                if resp.status_code == 200 and len(resp.content) > 1000:
                    output_path.write_bytes(resp.content)
                    # Validate the output image
                    if _validate_output_image(output_path):
                        return str(output_path)
                    else:
                        print(f"    Output image failed validation (attempt {attempt + 1}/2)")
                        if attempt == 0:
                            continue  # retry
                        # On second failure, still return the image (imperfect > missing)
                        return str(output_path)
                else:
                    print(f"  Failed to download Replicate output: {resp.status_code}")
                    if attempt == 0:
                        continue
                    return None
        except Exception as e:
            err_str = str(e)
            print(f"  Replicate generation failed (attempt {attempt + 1}/2): {e}")
            # Handle rate limiting — wait and retry
            if "429" in err_str or "throttled" in err_str.lower():
                wait = 12  # Replicate low-credit limit is 6/min → 10s per req
                print(f"    Rate limited — waiting {wait}s before retry...")
                await asyncio.sleep(wait)
            if attempt == 0:
                continue
            return None
    return None


async def _generate_with_pollinations(prompt: str, output_path: Path, seed: int = 42) -> str | None:
    """Generate an image using Pollinations.ai (free, no API key)."""
    encoded_prompt = urllib.parse.quote(prompt)
    url = POLLINATIONS_URL.format(prompt=encoded_prompt, seed=seed)

    for attempt in range(3):
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
            resp = await client.get(url)
            if resp.status_code == 200 and len(resp.content) > 1000:
                output_path.write_bytes(resp.content)
                return str(output_path)
            elif resp.status_code == 429 or resp.status_code >= 500:
                wait = (attempt + 1) * 5
                print(f"  Pollinations rate limited, retrying in {wait}s...")
                await asyncio.sleep(wait)
            else:
                print(f"  Pollinations returned status {resp.status_code}, size {len(resp.content)}")
                return None
    return None


def _detect_and_crop_collage(image_path: str) -> str | None:
    """Detect collage/grid images BEFORE rembg and crop to a single product cell.

    Analyzes the original image for grid patterns (strong horizontal/vertical
    dividing lines near the center). Returns path to cropped single-product
    image, or None if no collage detected.
    """
    import numpy as np

    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]

    # Too small to reliably detect grid
    if h < 80 or w < 80:
        return None

    gray = np.mean(arr, axis=2)

    # Look for vertical dividing line near center (x = 35%-65% of width)
    # A grid line shows as a column where adjacent columns have very different content
    center_region_x = slice(int(w * 0.35), int(w * 0.65))
    # Compute horizontal gradient (difference between adjacent columns)
    h_grad = np.abs(np.diff(gray, axis=1)).mean(axis=0)

    # Look for horizontal dividing line near center (y = 35%-65% of height)
    center_region_y = slice(int(h * 0.35), int(h * 0.65))
    v_grad = np.abs(np.diff(gray, axis=0)).mean(axis=1)

    # Find peaks in the center region
    h_center = h_grad[center_region_x]
    v_center = v_grad[center_region_y]

    # A grid line produces a gradient peak significantly above the median
    # Use high threshold (8x) to avoid false positives on single products
    # that have strong edges (e.g., product on white background)
    h_median = np.median(h_grad)
    v_median = np.median(v_grad)
    h_threshold = max(h_median * 8.0, 15.0)  # at least 15 absolute
    v_threshold = max(v_median * 8.0, 15.0)

    has_vertical_split = np.any(h_center > h_threshold)
    has_horizontal_split = np.any(v_center > v_threshold)

    if has_vertical_split and has_horizontal_split:
        # Both splits detected → likely a 2x2 grid collage
        # Find the split positions
        v_split_x = int(w * 0.35) + int(np.argmax(h_center))
        h_split_y = int(h * 0.35) + int(np.argmax(v_center))

        # Crop to the top-left cell (usually the "hero" product image)
        # Add small margin to avoid cutting into the product
        margin = 3
        cell = img.crop((margin, margin, v_split_x - margin, h_split_y - margin))

        # Verify the cell isn't too small or mostly blank
        cell_arr = np.array(cell)
        if cell.width >= 50 and cell.height >= 50:
            cell_std = np.std(cell_arr)
            if cell_std > 20:  # has meaningful content
                # Save to temp file
                crop_path = image_path.replace(".png", "_cropped.png").replace(".jpg", "_cropped.jpg")
                cell.save(crop_path)
                print(f"    Collage detected ({w}x{h}) — cropped to top-left cell ({cell.width}x{cell.height})")
                return crop_path

    return None


async def _ai_upscale(image_path: str, output_path: str, scale: int = 4) -> str:
    """Upscale an image using Real-ESRGAN via Replicate.

    Returns the output path. Falls back to LANCZOS if Replicate fails.
    Cost: ~$0.003/image.
    """
    settings = get_settings()
    if not settings.REPLICATE_API_TOKEN:
        return image_path  # No token, skip AI upscaling

    try:
        import replicate
        os.environ["REPLICATE_API_TOKEN"] = settings.REPLICATE_API_TOKEN

        with open(image_path, "rb") as f:
            output = await asyncio.to_thread(
                replicate.run,
                "nightmareai/real-esrgan:f121d640bd286e1fdc67f9799164c1d5be36ff74576ee11c803ae5b665dd46aa",
                input={
                    "image": f,
                    "scale": scale,
                    "face_enhance": False,
                },
            )

        # Download result
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.get(str(output))
            if resp.status_code == 200 and len(resp.content) > 1000:
                Path(output_path).write_bytes(resp.content)
                upscaled = Image.open(output_path)
                print(f"    AI upscaled: {Image.open(image_path).size} → {upscaled.size}")
                return output_path
    except Exception as e:
        print(f"    AI upscale failed ({e}) — falling back to LANCZOS")

    return image_path  # Fallback: return original


def _remove_background(image_path: str) -> Image.Image:
    """Remove background using rembg (local, free). Returns RGBA image, auto-cropped."""
    from rembg import remove
    img = Image.open(image_path)
    result = remove(img)
    # Auto-crop transparent padding so product fills its bounding box
    bbox = result.getbbox()
    if bbox:
        result = result.crop(bbox)
    return result


def _isolate_main_product(product_rgba: Image.Image, original_path: str) -> tuple[Image.Image, bool]:
    """Isolate the main product from collage images and detect packaging failures.

    Returns (processed_image, bg_removal_succeeded).
    If bg-removal failed (packaging still intact), returns (original, False).
    """
    import numpy as np

    rgba_arr = np.array(product_rgba)
    alpha = rgba_arr[:, :, 3]
    total_pixels = alpha.shape[0] * alpha.shape[1]
    opaque_pixels = np.count_nonzero(alpha > 128)
    opaque_ratio = opaque_pixels / total_pixels if total_pixels > 0 else 0

    # If >85% opaque, bg-removal barely worked (product in packaging or bg-removal failed)
    if opaque_ratio > 0.85:
        print(f"    BG removal ineffective (opaque ratio: {opaque_ratio:.0%}) — using original image")
        original = Image.open(original_path).convert("RGBA")
        return original, False

    # Detect multiple disconnected objects (collage detection)
    # Use a simple approach: find connected components via flood-fill on binary mask
    binary = (alpha > 128).astype(np.uint8)

    # Find bounding boxes of connected regions using contour-like approach
    # Label connected components using scipy if available, otherwise use a simpler heuristic
    try:
        from scipy import ndimage
        from scipy.ndimage import binary_erosion

        # Try increasing erosion levels to separate closely-spaced objects (collages)
        # Scale relative to image size — small images need proportionally more erosion
        from scipy.ndimage import binary_erosion as _erode, binary_dilation
        min_dim = min(binary.shape)
        erosion_levels = [max(3, int(min_dim * r)) for r in [0.05, 0.08, 0.12, 0.17]]

        labeled, num_features = ndimage.label(binary)
        best_erosion = 0

        # Count only significant components (>1% of total opaque area) — ignore noise pixels
        if num_features > 1:
            min_component_size = opaque_pixels * 0.01
            sig_components = sum(
                1 for i in range(1, num_features + 1)
                if ndimage.sum(binary, labeled, i) > min_component_size
            )
        else:
            sig_components = num_features

        if sig_components <= 1:
            # Only 1 real object (rest is noise) — try erosion to separate collage items
            for iters in erosion_levels:
                eroded = _erode(binary, iterations=iters).astype(np.uint8)
                if np.count_nonzero(eroded) < binary.sum() * 0.15:
                    break  # Too much erosion — would destroy objects
                labeled_e, num_e = ndimage.label(eroded)
                # Count significant components after erosion (ignore noise)
                eroded_total = np.count_nonzero(eroded)
                sig_e = sum(
                    1 for i in range(1, num_e + 1)
                    if ndimage.sum(eroded, labeled_e, i) > eroded_total * 0.05
                )
                if sig_e > 1:
                    labeled, num_features = labeled_e, num_e
                    best_erosion = iters
                    break


        if num_features > 1:
            # Multiple objects detected — find the largest one
            component_sizes = ndimage.sum(
                binary if best_erosion == 0 else _erode(binary, iterations=best_erosion).astype(np.uint8),
                labeled, range(1, num_features + 1)
            )
            largest_idx = np.argmax(component_sizes) + 1

            if best_erosion > 0:
                # Map eroded component back to original mask
                eroded_component = (labeled == largest_idx)
                expanded = binary_dilation(eroded_component, iterations=best_erosion + 5)
                largest_mask = (expanded & binary.astype(bool)).astype(np.uint8) * 255
            else:
                largest_mask = (labeled == largest_idx).astype(np.uint8) * 255
            # Apply mask to original RGBA
            result = product_rgba.copy()
            result_arr = np.array(result)
            result_arr[:, :, 3] = np.minimum(result_arr[:, :, 3], largest_mask)
            result = Image.fromarray(result_arr)

            # Crop to bounding box
            bbox = result.getbbox()
            if bbox:
                result = result.crop(bbox)
                print(f"    Isolated main product from {num_features} objects (largest component)")
            return result, True
    except ImportError:
        # scipy not available — use a simpler heuristic
        # Split image into quadrants and check if objects are in multiple quadrants
        h, w = binary.shape
        quadrants = [
            binary[:h//2, :w//2],    # top-left
            binary[:h//2, w//2:],    # top-right
            binary[h//2:, :w//2],    # bottom-left
            binary[h//2:, w//2:],    # bottom-right
        ]
        active_quadrants = sum(1 for q in quadrants if q.sum() > total_pixels * 0.05)

        if active_quadrants >= 3:
            # Objects spread across 3+ quadrants — likely a collage
            # Crop to center 50% as a rough isolation
            margin_h, margin_w = h // 4, w // 4
            center_mask = np.zeros_like(alpha)
            center_mask[margin_h:h-margin_h, margin_w:w-margin_w] = 255
            result = product_rgba.copy()
            result_arr = np.array(result)
            result_arr[:, :, 3] = np.minimum(result_arr[:, :, 3], center_mask)
            result = Image.fromarray(result_arr)
            bbox = result.getbbox()
            if bbox:
                result = result.crop(bbox)
                print(f"    Isolated center product from likely collage ({active_quadrants} active quadrants)")
            return result, True

    return product_rgba, True


def _composite_product_on_background(
    product_rgba: Image.Image,
    background_path: str,
    output_path: Path,
    product_scale: float = 0.55,
    position: str = "center",
) -> str:
    """Composite the real bg-removed product onto a generated background."""
    bg = Image.open(background_path).convert("RGBA").resize((1024, 1024))

    # Scale product to fit nicely on background
    prod = product_rgba.copy()
    max_dim = int(1024 * product_scale)
    prod.thumbnail((max_dim, max_dim), Image.LANCZOS)

    # Position the product
    if position == "center":
        x = (1024 - prod.width) // 2
        y = (1024 - prod.height) // 2 + 50  # Slightly lower for natural look
    elif position == "center-lower":
        x = (1024 - prod.width) // 2
        y = 1024 - prod.height - 80
    elif position == "hands-area":
        # Position in lower-center where a person's hands would be (not over face)
        x = (1024 - prod.width) // 2
        y = 1024 - prod.height - 180
    else:
        x = (1024 - prod.width) // 2
        y = (1024 - prod.height) // 2

    # Add subtle shadow under product
    shadow = Image.new("RGBA", (prod.width + 20, 30), (0, 0, 0, 0))
    for i in range(30):
        alpha = int(40 * (1 - i / 30))
        for px in range(shadow.width):
            shadow.putpixel((px, i), (0, 0, 0, alpha))
    shadow = shadow.filter(ImageFilter.GaussianBlur(8))
    shadow_y = y + prod.height - 10
    bg.paste(shadow, (x - 10, shadow_y), shadow)

    # Composite product onto background
    bg.paste(prod, (x, y), prod)

    # Convert to RGB and save
    final = bg.convert("RGB")
    final.save(str(output_path), quality=95)
    return str(output_path)


async def _create_white_bg_product_async(
    product_rgba: Image.Image,
    output_path: Path,
    use_ai_upscale: bool = True,
) -> str:
    """Place bg-removed product on a clean white gradient background (catalog style).

    Uses AI upscaling (Real-ESRGAN) for small products instead of LANCZOS blur.
    Falls back to LANCZOS if AI upscaling is unavailable.
    """
    bg = Image.new("RGB", (1024, 1024), (255, 255, 255))

    prod = product_rgba.copy()
    target_size = 800  # product should fill ~80% of canvas
    w, h = prod.size

    # If product is small and AI upscale is enabled, upscale first
    if use_ai_upscale and max(w, h) < 400:
        # Save RGBA to temp file for AI upscaler
        temp_path = str(output_path).replace(".png", "_temp_upscale.png")
        prod.save(temp_path)
        upscaled_path = str(output_path).replace(".png", "_upscaled.png")
        result_path = await _ai_upscale(temp_path, upscaled_path, scale=4)
        if result_path == upscaled_path:
            # AI upscale succeeded — load the upscaled image
            upscaled = Image.open(upscaled_path).convert("RGBA")
            prod = upscaled
            w, h = prod.size
        # Clean up temp files
        for p in [temp_path, upscaled_path]:
            try:
                os.remove(p)
            except OSError:
                pass

    scale = target_size / max(w, h)

    if scale > 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        prod = prod.resize((new_w, new_h), Image.LANCZOS)
    else:
        prod.thumbnail((target_size, target_size), Image.LANCZOS)

    # Center it
    x = (1024 - prod.width) // 2
    y = (1024 - prod.height) // 2

    bg.paste(prod, (x, y), prod)
    bg.save(str(output_path), quality=95)
    return str(output_path)


def _create_white_bg_product(product_rgba: Image.Image, output_path: Path) -> str:
    """Sync wrapper — uses LANCZOS only (for free mode or when called synchronously)."""
    bg = Image.new("RGB", (1024, 1024), (255, 255, 255))

    prod = product_rgba.copy()
    target_size = 800
    w, h = prod.size
    scale = target_size / max(w, h)

    if scale > 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        prod = prod.resize((new_w, new_h), Image.LANCZOS)
    else:
        prod.thumbnail((target_size, target_size), Image.LANCZOS)

    x = (1024 - prod.width) // 2
    y = (1024 - prod.height) // 2

    bg.paste(prod, (x, y), prod)
    bg.save(str(output_path), quality=95)
    return str(output_path)


async def generate_image_variations(
    image_path: str,
    specs: dict,
    output_dir: str,
    product_id: int,
) -> list[str]:
    """Generate image variations while preserving the real product appearance."""
    generated_paths = []
    _, scene = _get_scene_for_product(specs)
    out = Path(output_dir) / f"product_{product_id}"
    out.mkdir(parents=True, exist_ok=True)

    # --- 1. Background Removal (local rembg) ---
    product_rgba = None
    try:
        print(f"  [Product {product_id}] Removing background...")
        product_rgba = await asyncio.to_thread(_remove_background, image_path)
        bg_path = out / "no_background.png"
        product_rgba.save(str(bg_path))
        generated_paths.append(str(bg_path))
    except Exception as e:
        print(f"  [Product {product_id}] Background removal failed: {e}")

    # --- 2. Clean White Background (catalog style) ---
    if product_rgba:
        try:
            white_path = out / "white_background.png"
            result = await asyncio.to_thread(
                _create_white_bg_product, product_rgba, white_path
            )
            generated_paths.append(result)
        except Exception as e:
            print(f"  [Product {product_id}] White background failed: {e}")

    # --- 3. Lifestyle Scene (generated bg + real product composite) ---
    if product_rgba:
        try:
            print(f"  [Product {product_id}] Generating lifestyle scene...")
            lifestyle_prompt = LIFESTYLE_BG_PROMPT.format(scene=scene)
            tmp_bg = out / "_tmp_lifestyle_bg.png"
            bg_result = await _generate_with_pollinations(lifestyle_prompt, tmp_bg, seed=product_id * 100)
            if bg_result:
                lifestyle_path = out / "lifestyle.png"
                result = await asyncio.to_thread(
                    _composite_product_on_background,
                    product_rgba, bg_result, lifestyle_path, 0.55, "center-lower"
                )
                generated_paths.append(result)
                tmp_bg.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [Product {product_id}] Lifestyle generation failed: {e}")

    # Small delay to avoid rate limiting
    await asyncio.sleep(2)

    # --- 4. Person Holding Product (generated scene + real product composite) ---
    if product_rgba:
        try:
            print(f"  [Product {product_id}] Generating person-using scene...")
            person_prompt = PERSON_HOLDING_PROMPT.format(scene=scene)
            tmp_bg = out / "_tmp_person_bg.png"
            bg_result = await _generate_with_pollinations(person_prompt, tmp_bg, seed=product_id * 200)
            if bg_result:
                person_path = out / "person_using.png"
                result = await asyncio.to_thread(
                    _composite_product_on_background,
                    product_rgba, bg_result, person_path, 0.40, "hands-area"
                )
                generated_paths.append(result)
                tmp_bg.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [Product {product_id}] Person-using generation failed: {e}")

    return generated_paths


def _sanitize_scene_prompt(prompt: str) -> str:
    """Sanitize a scene prompt to prevent text-burn artifacts in Flux models.

    Flux models have strong text-rendering capabilities — photography jargon
    like "professional e-commerce photography, studio quality, 4k" gets rendered
    as visible text in the image. This strips those phrases and adds a
    product-preservation prefix.
    """
    # Remove trailing photography jargon that causes text-burn
    text_burn_patterns = [
        r",?\s*professional\s+[\w\-]+\s+photography[\w\s,]*$",
        r",?\s*studio\s+quality[\w\s,]*$",
        r",?\s*\d+[kK]\s*(resolution)?[\w\s,]*$",
        r",?\s*photorealistic[\w\s,]*$",
        r",?\s*high[\s\-]?quality[\w\s,]*$",
        r",?\s*commercial\s+[\w]+\s+photography[\w\s,]*$",
    ]
    for pattern in text_burn_patterns:
        prompt = re.sub(pattern, "", prompt, flags=re.IGNORECASE)

    # Remove any remaining dangling commas and extra whitespace
    prompt = re.sub(r"\s*,\s*$", "", prompt).strip()

    # Cap at 25 words to reduce text-burn risk
    words = prompt.split()
    if len(words) > 25:
        prompt = " ".join(words[:25])

    prompt = f"Place this product {prompt}. Keep the product clearly visible and centered. Do not add any text, labels, or writing to the image."

    return prompt


RETRY_SCENE_PROMPTS = [
    "On a clean wooden table in a bright modern room with warm natural window light",
    "On a white marble countertop with soft diffused lighting and a small plant",
    "On a light oak shelf in a minimalist room with neutral tones",
]


async def generate_premium_images(
    image_path: str,
    scene_prompts: list[str],
    output_dir: str,
    product_id: int,
    aspect_ratio: str = "1:1",
) -> list[str]:
    """Generate professional lifestyle images using Flux Kontext (Pro or Max).

    Kontext receives the real product image + a scene description and generates
    the product naturally placed in that scene. Scene prompts are sanitized to prevent
    text-burn artifacts and ensure product preservation.

    On validation failure, retries with a simple neutral scene prompt instead of
    rephrasing the same prompt (which tends to fail the same way).
    """
    settings = get_settings()
    generated_paths = []
    out = Path(output_dir) / f"product_{product_id}"
    out.mkdir(parents=True, exist_ok=True)

    for i, prompt in enumerate(scene_prompts, start=1):
        try:
            # Rate limit: space out Replicate calls to stay under 6/min limit
            if i > 1:
                await asyncio.sleep(12)
            scene_path = out / f"premium_scene_{i}.png"
            sanitized = _sanitize_scene_prompt(prompt)
            model_label = settings.IMAGE_GEN_MODEL.split("/")[-1].replace("flux-", "").title()
            print(f"  [Product {product_id}] Generating scene {i}/{len(scene_prompts)} ({model_label})...")
            print(f"    Prompt: {sanitized}")
            result = await _generate_with_replicate(image_path, sanitized, scene_path, aspect_ratio)
            if result:
                generated_paths.append(result)
        except Exception as e:
            print(f"  [Product {product_id}] Premium scene {i} failed: {e}")

    return generated_paths


REPLICATE_COST = {
    "black-forest-labs/flux-kontext-pro": 0.040,
    "black-forest-labs/flux-kontext-max": 0.080,
}


def estimate_image_gen_cost(num_generated: int, premium: bool = False) -> float:
    """Estimate image generation cost. Free stack = $0, premium = model-dependent."""
    if premium:
        settings = get_settings()
        cost = REPLICATE_COST.get(settings.IMAGE_GEN_MODEL, 0.040)
        return num_generated * cost
    return 0.0
