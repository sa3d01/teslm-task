"""Vision service: Analyzes product images using Groq's Llama 4 Scout vision model.

Two-call strategy:
  Call 1: Product identification + English description + specifications + scene prompts
  Call 2: Arabic translation only (isolated for cleaner output)
"""

import base64
import io
import json
import re
import unicodedata
import httpx
from pathlib import Path
from PIL import Image

from app.config import get_settings


def _resize_image_for_api(image_path: str, max_size: int = 1024, max_bytes: int = 3_500_000) -> bytes:
    """Resize image to fit within Groq's limits."""
    img = Image.open(image_path)
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    if img.mode == "RGBA":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    data = buf.getvalue()
    # If still too large, reduce quality
    quality = 75
    while len(data) > max_bytes and quality > 20:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
        quality -= 10
    return data


# --- Call 1: English + Specs + Scene Prompts (with image) ---
ENGLISH_PROMPT = """You are an expert e-commerce product copywriter.
{product_hint}
Return a JSON object with these keys: "description_en", "specifications", "scene_prompts".

STEP 1 — IDENTIFY THE PRODUCT:
Look closely at the image. Read any text, labels, or branding visible.
Identify the EXACT product type. Do not guess.
Common mistakes: lunch boxes are NOT pet feeders, pencil sharpeners are NOT toys.

STEP 2 — ENGLISH DESCRIPTION (key: "description_en"):
Write a professional product description (150-250 words) in English only.
Include a compelling headline, key features, use cases, and a call to action.
Do NOT start with template phrases like "A professional, SEO-friendly description".
Just write the actual description directly.

STEP 3 — SPECIFICATIONS (key: "specifications"):
A JSON object with these fields (estimate if not visible):
- product_name: accurate English name based on what the product actually is
- product_name_ar: accurate Arabic translation of the product name (Arabic script only)
- category, estimated_dimensions, estimated_weight, material, color
- key_features: list of 4-6 features
- suitable_for, package_contents

STEP 4 — SCENE PROMPTS (key: "scene_prompts"):
Generate exactly 3 short scene descriptions (10-20 words each).
An AI will place the product into these scenes.

Rules:
- Describe ONLY the environment: surface, nearby objects, lighting
- The product must be resting on a surface — NO hands holding, gripping, or touching it
- Do NOT mention the product name or type
- Do NOT add "professional photography", "studio quality", "4k" or similar terms
- Do NOT include people's hands or bodies interacting with the product

Examples:
- "On a sunlit kitchen counter next to fresh herbs and a wooden cutting board"
- "On a bright colorful kids' desk with crayons and stickers scattered nearby"
- "Leaning against a clean glass window in a modern bathroom with folded towels"

Return ONLY valid JSON, no markdown fences."""


# --- Call 2: Arabic Translation (text only, no image) ---
ARABIC_PROMPT = """You are a professional Arabic translator specializing in Saudi e-commerce.

Translate the following product description and name into Modern Standard Arabic (فصحى).

RULES — STRICTLY FOLLOW:
- Write ONLY in Arabic script. No English words, no Latin characters, no Chinese characters.
- If a technical term has no Arabic equivalent, transliterate it to Arabic script (e.g., LCD → إل سي دي).
- Brand names should be transliterated to Arabic script (e.g., Fisher-Price → فيشر برايس).
- Use natural Saudi-market language and proper grammar.
- Use "حيوانات أليفة" for pets, proper إضافة constructions, correct gender agreement.
- The Arabic description should be 150-250 words, marketing-quality.
- Include: an attractive headline, features and benefits, use cases, and a call to purchase.

BAD examples (do NOT produce these):
- "أي items أخرى" ← English word "items" mixed in
- "مبشرة أقلام الأرنب كawaii" ← English "awaii" mixed in
- "ال dirt بشكل فعال" ← English "dirt" mixed in
- "هو必須 لكل منزل" ← Chinese characters mixed in

Product name (English): {product_name}
English description to translate:
{description_en}

Return ONLY valid JSON with these keys: "description_ar", "product_name_ar"
No markdown fences, no extra text."""


def _build_english_prompt(product_name: str | None = None) -> str:
    """Build the English vision prompt with optional product name hint."""
    if product_name:
        hint = f'\nThe product is known as: "{product_name}". Use this as context but rely on what you see in the image.\n'
    else:
        hint = ""
    return ENGLISH_PROMPT.replace("{product_hint}", hint)


def _parse_json_safe(content: str) -> dict | None:
    """Parse JSON from LLM output, handling common issues."""
    # Try direct parse first
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown fences
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding first { ... } block
    match = re.search(r"\{[\s\S]*\}", content)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def _validate_arabic_output(description_ar: str) -> tuple[bool, str]:
    """Validate Arabic text purity. Returns (is_valid, reason)."""
    if not description_ar:
        return False, "empty"

    # Arabic prompt leakage — ALLaM reproduces instruction phrases as headers
    leakage_phrases = ["عنوان جذاب:", "الميزات والفوائد:", "حالات الاستخدام:", "دعوة للشراء:"]
    for phrase in leakage_phrases:
        if phrase in description_ar:
            return False, f"prompt leakage: '{phrase}'"

    # Non-Arabic script detection (whitelist approach)
    # Allow: Arabic (U+0600–U+06FF, U+0750–U+077F, U+FB50–U+FDFF, U+FE70–U+FEFF),
    #        digits, punctuation, whitespace
    foreign_chars = []
    letter_count = 0
    for ch in description_ar:
        if unicodedata.category(ch).startswith("L"):  # Any letter
            letter_count += 1
            cp = ord(ch)
            is_arabic = (
                0x0600 <= cp <= 0x06FF     # Arabic
                or 0x0750 <= cp <= 0x077F  # Arabic Supplement
                or 0xFB50 <= cp <= 0xFDFF  # Arabic Presentation Forms-A
                or 0xFE70 <= cp <= 0xFEFF  # Arabic Presentation Forms-B
                or 0x0870 <= cp <= 0x089F  # Arabic Extended-B
                or 0x08A0 <= cp <= 0x08FF  # Arabic Extended-A
            )
            if not is_arabic:
                foreign_chars.append(ch)

    if letter_count > 0 and len(foreign_chars) > 0:
        sample = "".join(foreign_chars[:10])
        return False, f"foreign characters ({len(foreign_chars)}): '{sample}'"

    return True, ""


async def _call_groq(payload: dict) -> str:
    """Make a Groq API call and return the content string."""
    settings = get_settings()
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if response.status_code != 200:
            error_detail = response.text
            print(f"Groq API error {response.status_code}: {error_detail}")
            response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]


async def analyze_product_image(image_path: str, product_name: str | None = None) -> dict:
    """Analyze a product image and return descriptions + specs.

    Uses a two-call strategy:
    1. Vision call with image → English description, specs, scene prompts
    2. Text call without image → Arabic translation
    """
    settings = get_settings()

    image_data = _resize_image_for_api(image_path)
    base64_image = base64.b64encode(image_data).decode("utf-8")

    # --- Call 1: English + Specs + Scene Prompts (vision) ---
    english_prompt = _build_english_prompt(product_name)
    payload_en = {
        "model": settings.VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": english_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ],
        "temperature": 0.3,
        "max_tokens": 2500,
        "response_format": {"type": "json_object"},
    }

    content_en = await _call_groq(payload_en)
    result_en = _parse_json_safe(content_en)

    if not result_en:
        print(f"  WARNING: Failed to parse English vision response, retrying...")
        # Retry once with lower temperature
        payload_en["temperature"] = 0.1
        content_en = await _call_groq(payload_en)
        result_en = _parse_json_safe(content_en)

    if not result_en:
        print(f"  ERROR: Could not parse vision response after retry")
        return {
            "description_en": "",
            "description_ar": "",
            "specifications": {},
            "scene_prompts": [],
        }

    # Validate and clean English output
    description_en = result_en.get("description_en", "")
    specifications = result_en.get("specifications", {})
    scene_prompts = result_en.get("scene_prompts", [])

    # Detect prompt leakage in English description
    leakage_phrases = [
        "SEO-friendly product description",
        "Compelling headline:",
        "Key features and benefits:",
        "Use cases and target audience:",
        "Call to action:",
    ]
    for phrase in leakage_phrases:
        if phrase.lower() in description_en.lower():
            print(f"  WARNING: Prompt leakage detected in English description — retrying with text model...")
            # Retry with the stronger text model for cleaner output
            retry_payload = {
                "model": settings.TEXT_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Rewrite this product description naturally. Remove any template headings like 'Compelling headline:', 'Key features:', 'Call to action:'. Write flowing, professional prose.\n\nOriginal:\n{description_en}\n\nReturn ONLY valid JSON: {{\"description_en\": \"...\"}}"
                    }
                ],
                "temperature": 0.3,
                "max_tokens": 1500,
                "response_format": {"type": "json_object"},
            }
            try:
                content_en_retry = await _call_groq(retry_payload)
                result_en_retry = _parse_json_safe(content_en_retry)
                if result_en_retry and result_en_retry.get("description_en"):
                    description_en = result_en_retry["description_en"]
            except Exception:
                pass  # Keep original if retry fails
            break

    # Check English description minimum length — vision model sometimes returns just a title
    if len(description_en) < 150:
        print(f"  WARNING: English description too short ({len(description_en)} chars) — retrying with text model...")
        product_label = product_name or specifications.get("product_name", "Product")
        retry_payload = {
            "model": settings.TEXT_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": f"Write a professional e-commerce product description (150-250 words) for: {product_label}. Brief hint: {description_en}\n\nReturn ONLY valid JSON: {{\"description_en\": \"...\"}}"
                }
            ],
            "temperature": 0.4,
            "max_tokens": 1500,
            "response_format": {"type": "json_object"},
        }
        try:
            content_retry = await _call_groq(retry_payload)
            result_retry = _parse_json_safe(content_retry)
            if result_retry and len(result_retry.get("description_en", "")) > len(description_en):
                description_en = result_retry["description_en"]
        except Exception:
            pass

    resolved_name = (
        product_name
        or specifications.get("product_name", "Product")
    )

    # --- Call 2: Arabic Translation (text only, using Arabic-specialized model) ---
    arabic_prompt = ARABIC_PROMPT.format(
        product_name=resolved_name,
        description_en=description_en,
    )

    # Use ALLaM (Saudi SDAIA model) for Arabic, fall back to text model
    arabic_model = settings.ARABIC_MODEL

    payload_ar = {
        "model": arabic_model,
        "messages": [
            {
                "role": "user",
                "content": arabic_prompt,
            }
        ],
        "temperature": 0.3,
        "max_tokens": 1500,
        "response_format": {"type": "json_object"},
    }

    description_ar = ""
    product_name_ar = ""
    try:
        content_ar = await _call_groq(payload_ar)
        result_ar = _parse_json_safe(content_ar)
        if result_ar:
            description_ar = result_ar.get("description_ar", "")
            product_name_ar = result_ar.get("product_name_ar", "")

            # Validate Arabic purity — check for foreign scripts and prompt leakage
            ar_valid, ar_reason = _validate_arabic_output(description_ar)
            if not ar_valid:
                print(f"  WARNING: Arabic validation failed ({ar_reason}) — retrying with text model...")
                payload_ar["model"] = settings.TEXT_MODEL
                payload_ar["messages"][0]["content"] = arabic_prompt + f"\n\nWARNING: Your previous response had issues: {ar_reason}. Write ONLY in Arabic script. No English, Chinese, Vietnamese, or any non-Arabic characters."
                content_ar_retry = await _call_groq(payload_ar)
                result_ar_retry = _parse_json_safe(content_ar_retry)
                if result_ar_retry:
                    description_ar = result_ar_retry.get("description_ar", description_ar)
                    product_name_ar = result_ar_retry.get("product_name_ar", product_name_ar)

            # Check minimum length — ALLaM 2 sometimes produces 1-sentence output
            if len(description_ar) < 150:
                print(f"  WARNING: Arabic too short ({len(description_ar)} chars) — retrying with text model...")
                payload_ar["model"] = settings.TEXT_MODEL
                payload_ar["messages"][0]["content"] = arabic_prompt
                content_ar_retry = await _call_groq(payload_ar)
                result_ar_retry = _parse_json_safe(content_ar_retry)
                if result_ar_retry and len(result_ar_retry.get("description_ar", "")) > len(description_ar):
                    description_ar = result_ar_retry["description_ar"]
                    product_name_ar = result_ar_retry.get("product_name_ar", product_name_ar)
    except Exception as e:
        print(f"  WARNING: Arabic translation with {arabic_model} failed: {e}, falling back to text model...")
        try:
            payload_ar["model"] = settings.TEXT_MODEL
            content_ar = await _call_groq(payload_ar)
            result_ar = _parse_json_safe(content_ar)
            if result_ar:
                description_ar = result_ar.get("description_ar", "")
                product_name_ar = result_ar.get("product_name_ar", "")
        except Exception as e2:
            print(f"  ERROR: Arabic translation failed completely: {e2}")

    # Final cleanup: strip any remaining foreign characters from Arabic text
    description_ar = _strip_foreign_chars(description_ar)
    product_name_ar = _strip_foreign_chars(product_name_ar)

    # Update specs with Arabic name from dedicated translation
    if product_name_ar and isinstance(specifications, dict):
        specifications["product_name_ar"] = product_name_ar

    return {
        "description_en": description_en,
        "description_ar": description_ar,
        "specifications": specifications,
        "scene_prompts": scene_prompts,
    }


def _strip_foreign_chars(text: str) -> str:
    """Remove non-Arabic letter characters, preserving punctuation/digits/whitespace."""
    if not text:
        return text
    result = []
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            cp = ord(ch)
            is_arabic = (
                0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F
                or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF
                or 0x0870 <= cp <= 0x08FF
            )
            if is_arabic:
                result.append(ch)
        else:
            result.append(ch)
    return " ".join("".join(result).split())
