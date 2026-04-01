# AI Product Description & Specification Generator

An AI-powered system that generates comprehensive product listings from product images alone. Built for Saudi e-commerce companies receiving product catalogs from Chinese suppliers with minimal product information.

## What It Does

Given a product image, the system:

1. **Generates bilingual descriptions** — Marketing-quality product descriptions in both Arabic and English using a two-call strategy (vision model for English, dedicated Arabic model for translation)
2. **Infers specifications** — Dimensions, materials, features, use cases — all estimated from the image alone
3. **Generates scene prompts** — The vision model creates 3 contextually appropriate scene descriptions per product (scales to any product type automatically)
4. **Creates image variations** — Two modes:
   - **Free**: Background-removed, white background, composited lifestyle scenes (Pollinations.ai)
   - **Premium**: Professional AI-generated lifestyle scenes with matched lighting, shadows, and perspective (Replicate Flux Kontext Max)

## Architecture

```
┌───────────────────────────────────────────────────────────┐
│                    Processing Pipeline                     │
├───────────────────────────────────────────────────────────┤
│                                                           │
│  python run.py products.xlsx                              │
│  ┌──────────┐    ┌────────────────┐    ┌───────────────┐ │
│  │  Excel    │───>│  Groq Vision   │──> │ Enriched      │ │
│  │  Input    │    │  (Llama 4      │    │ Excel +       │ │
│  │ (images)  │    │   Scout)       │    │ ZIP           │ │
│  └──────────┘    │  + ALLaM 2     │    └───────────────┘ │
│                  │  (Arabic)      │                       │
│                  └────────────────┘                       │
│                        │                                  │
│          ┌─────────────┼──────────────┐                   │
│          v             v              v                   │
│  ┌──────────────┐ ┌─────────┐ ┌──────────────┐          │
│  │ Preprocessing │ │ Pollin. │ │ Kontext Max  │          │
│  │ rembg +      │ │ (free)  │ │ (premium)    │          │
│  │ isolation    │ │         │ │              │          │
│  └──────────────┘ └─────────┘ └──────────────┘          │
└───────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| CLI / Backend | Python + FastAPI | CLI for direct use, API for integration |
| Vision (Call 1) | Groq API (Llama 4 Scout) | Free, fast inference, strong multilingual |
| Arabic (Call 2) | Groq API (ALLaM 2 / Llama 3.3 70B) | ALLaM is SDAIA's Saudi-optimized model |
| Image Gen (free) | Pollinations.ai (FLUX) | Free, no API key required |
| Image Gen (premium) | Replicate (Flux Kontext Max) | Image-conditioned scene generation, $0.08/image |
| Background Removal | rembg + scipy isolation | Free, runs locally, handles collages |
| Excel Processing | openpyxl | Handles embedded images |

## Quick Start

### 1. Clone & Setup

```bash
cd teslm-task
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` and add your keys:
- **Groq API Key** (required): Get free at [console.groq.com](https://console.groq.com)
- **Replicate API Token** (optional, for premium endpoint): Get at [replicate.com](https://replicate.com)

The free endpoint needs only the Groq key. Pollinations.ai and rembg require no keys.

### 3. Create Sample Excel (Optional)

```bash
python create_sample_excel.py
```

This creates `sample_products.xlsx` from the images in `sample-images/`.

### 4. Run

```bash
# Process all products (premium mode — AI-generated scenes)
python run.py sample_products.xlsx

# Process specific products by number
python run.py sample_products.xlsx --products 1 3 5

# Process a single product
python run.py sample_products.xlsx --products 1

# Free mode (no Replicate API key needed)
python run.py sample_products.xlsx --free

# Limit number of products
python run.py sample_products.xlsx --max 5
```

Output is saved to `output/premium_<timestamp>/` with:
- `enriched_products.xlsx` — Excel with embedded images, descriptions, and specs
- `generated_images.zip` — All generated images
- `product_N/` folders — Individual product images

### Alternative: API Server

A FastAPI server is also available for integration:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

## How It Works

### Two-Call Vision Strategy

Instead of asking a single model to do everything (which causes language mixing and quality issues), the system uses two specialized calls:

1. **Call 1 — Vision + English** (Llama 4 Scout with image): Product identification, English description, specifications, and 3 scene prompts. Includes negative examples to prevent misidentification.
2. **Call 2 — Arabic Translation** (ALLaM 2, text only): Dedicated Arabic translation with purity validation. Falls back to Llama 3.3 70B if ALLaM fails.

This separation produces cleaner Arabic output with no English/Chinese character mixing.

### Image Preprocessing Pipeline

Raw supplier images are often collages, packaged products, or cluttered. The preprocessing pipeline handles this:

1. **Background removal** (rembg) — extracts product from background
2. **Product isolation** (scipy connected components) — detects and handles:
   - Collages with multiple items → keeps the largest object
   - Failed bg-removal (>85% opaque) → falls back to original image
3. **White background** — clean product on white canvas, fed to the AI generator

### Scene Generation Pipeline

Vision-generated scene prompts are sanitized and the scene input is optimized:
- **Aspect-ratio-aware canvas**: matches product shape (3:4, 4:3, 1:1) from RGBA bounding box
- **Area-based product scaling**: products cover 35% of canvas area via RGBA crop
- **Surface-based prompts only**: no hand interactions (causes Kontext to distort product scale)
- **Category-aware filtering**: validates prompts match product type (kitchen items get kitchen scenes)
- **Anti-text-burn**: photography jargon stripped, "no text" directive appended, capped at 25 words
- **Fallback prompts**: 3 neutral scene fallbacks if vision model returns fewer than 3

### Output Validation

Generated images are validated before inclusion:
- Dimension check (>=256px), color variance (std>=15), per-channel std (>=10)
- **Text burn detection**: edge-ratio analysis (1.5% threshold) catches rendered text artifacts
- On failure: retry with completely different neutral scene, then accept imperfect result over missing
- **AI upscaling**: Real-ESRGAN via Replicate for products <400px (prevents blur from LANCZOS upscaling)

## Response Format

```json
{
  "total_products": 10,
  "successful": 10,
  "failed": 0,
  "total_cost_usd": 0.00,
  "cost_per_product_avg_usd": 0.00,
  "production_cost_usd": 2.40,
  "production_cost_per_product_avg_usd": 0.24,
  "excel_path": "output/batch_xxx/enriched_products.xlsx",
  "zip_path": "output/batch_xxx/generated_images.zip",
  "products": [
    {
      "product_id": 1,
      "product_name": "LCD Writing Tablet for Kids",
      "description_en": "...",
      "description_ar": "...",
      "specifications": { ... },
      "generated_images": ["output/.../scene_1.png", ...],
      "cost_usd": 0.00,
      "production_cost_usd": 0.24,
      "status": "success"
    }
  ]
}
```

## Cost Estimation

### Prototype (Current — All Free)

| Service | Cost per Product | 1,000 Products | 10,000 Products |
|---------|-----------------|----------------|-----------------|
| Groq Vision (Llama 4 Scout) | $0.000 (free) | $0.00 | $0.00 |
| Groq Arabic (ALLaM 2) | $0.000 (free) | $0.00 | $0.00 |
| Pollinations.ai FLUX (2 images) | $0.000 (free) | $0.00 | $0.00 |
| rembg background removal (local) | $0.000 (free) | $0.00 | $0.00 |
| **Total** | **$0.000** | **$0.00** | **$0.00** |

### Premium (Flux Kontext Max)

| Approach | Cost per Product | 1,000 Products | 10,000 Products |
|----------|-----------------|----------------|-----------------|
| Flux Kontext Max (current) | ~$0.24 | ~$240 | ~$2,400 |
| Self-hosted GPU (Vast.ai) | ~$0.001 | ~$175 (fixed) | ~$175 (fixed) |

## Project Structure

```
teslm-task/
├── run.py                   # CLI entry point — primary way to run
├── app/
│   ├── main.py              # FastAPI application (alternative API access)
│   ├── config.py            # Settings (VISION_MODEL, TEXT_MODEL, ARABIC_MODEL)
│   ├── models.py            # Pydantic data models
│   ├── api/
│   │   └── routes.py        # Core processing logic
│   └── services/
│       ├── vision.py        # Two-call Groq: vision + Arabic translation
│       ├── image_gen.py     # Image gen + rembg + isolation + validation
│       └── excel.py         # Excel read/write operations
├── output/                  # Generated output files
├── .env.example             # Environment variable template
├── requirements.txt         # Python dependencies
├── create_sample_excel.py   # Utility to create test Excel
├── README.md                # This file
```

## Model Configuration

Models are configurable via environment variables:

```env
VISION_MODEL=meta-llama/llama-4-scout-17b-16e-instruct    # Vision analysis (Call 1)
TEXT_MODEL=llama-3.3-70b-versatile                          # English retries + Arabic fallback
ARABIC_MODEL=allam-2-7b                                     # Arabic translation (Call 2)
IMAGE_GEN_MODEL=black-forest-labs/flux-kontext-max          # Scene generation ($0.08/image)
```

### Premium Image Generation

The premium mode uses **Flux Kontext Max** for all 3 scenes:
- Vision model generates surface-based scene prompts (10-20 words)
- Prompts sanitized to prevent text-burn, category-filtered for relevance
- Preprocessing: bg-removal → product isolation → aspect-ratio canvas with area-based scaling
- Output validation with text burn detection + retry with neutral fallback scene

**Saudi cultural compliance:** The vision prompt enforces no people, faces, or human bodies in any scene.

## Error Handling

- If one product fails during batch processing, the rest continue
- Failed products are marked with `status: "failed"` and include error details
- The enriched Excel includes all products regardless of status
- Image generation retries once on validation failure before accepting
- Arabic translation falls back to Llama 3.3 70B if ALLaM 2 fails
