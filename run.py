#!/usr/bin/env python3
"""CLI script to process product images and generate descriptions + scene images.

Usage:
    # Process all products (premium mode)
    python run.py sample_products.xlsx

    # Process specific products by number (1-indexed as they appear in Excel)
    python run.py sample_products.xlsx --products 1 3 5

    # Process a single product
    python run.py sample_products.xlsx --products 1

    # Free mode (Pollinations, no Replicate API key needed)
    python run.py sample_products.xlsx --free

    # Limit number of products
    python run.py sample_products.xlsx --max 5
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.config import get_settings
from app.services.excel import extract_products_from_excel, create_enriched_excel, create_zip_from_output
from app.api.routes import process_single_product


async def main():
    parser = argparse.ArgumentParser(
        description="Generate product descriptions and scene images from an Excel file.",
    )
    parser.add_argument("excel_file", help="Path to the input Excel file (.xlsx)")
    parser.add_argument("--products", nargs="+", type=int, help="Product numbers to process (1-indexed, e.g. --products 1 3 5)")
    parser.add_argument("--max", type=int, default=None, help="Max number of products to process")
    parser.add_argument("--free", action="store_true", help="Use free image generation (Pollinations) instead of premium (Replicate)")

    args = parser.parse_args()

    # Validate input file
    excel_path = Path(args.excel_file)
    if not excel_path.exists():
        print(f"Error: File not found: {excel_path}")
        sys.exit(1)
    if not excel_path.suffix.lower() in (".xlsx", ".xls"):
        print(f"Error: Expected an Excel file (.xlsx), got: {excel_path.suffix}")
        sys.exit(1)

    settings = get_settings()
    premium = not args.free

    if premium and not settings.REPLICATE_API_TOKEN:
        print("Error: REPLICATE_API_TOKEN not set in .env — required for premium mode.")
        print("  Use --free for free mode, or add your token to .env")
        sys.exit(1)

    # Read Excel
    print(f"Reading {excel_path}...")
    file_bytes = excel_path.read_bytes()
    products = extract_products_from_excel(file_bytes)

    if not products:
        print("Error: No products found in the Excel file.")
        sys.exit(1)

    print(f"Found {len(products)} products in Excel.\n")

    # Filter by --products flag
    if args.products:
        selected = []
        for num in args.products:
            if num < 1 or num > len(products):
                print(f"Warning: Product #{num} out of range (1-{len(products)}), skipping.")
                continue
            selected.append(products[num - 1])
        if not selected:
            print("Error: No valid products selected.")
            sys.exit(1)
        products = selected
        print(f"Selected {len(products)} product(s): {args.products}\n")

    # Apply --max limit
    if args.max and args.max < len(products):
        products = products[:args.max]
        print(f"Limited to first {args.max} products.\n")

    # Setup output directory
    mode = "premium" if premium else "batch"
    batch_id = f"{mode}_{int(time.time())}"
    output_dir = Path(settings.OUTPUT_DIR) / batch_id
    output_dir.mkdir(parents=True, exist_ok=True)

    from app.services.image_gen import REPLICATE_COST
    model_name = settings.IMAGE_GEN_MODEL.split("/")[-1].replace("flux-", "").title()
    mode_label = f"PREMIUM ({model_name})" if premium else "FREE (Pollinations)"
    per_product = REPLICATE_COST.get(settings.IMAGE_GEN_MODEL, 0.04) * 3
    cost_note = f"~${per_product * len(products):.2f}" if premium else "$0.00"
    print(f"Mode: {mode_label}")
    print(f"Products: {len(products)}")
    print(f"Estimated cost: {cost_note}")
    print(f"Output: {output_dir}\n")
    print("=" * 60)

    # Process products with concurrency control
    start_time = time.time()
    semaphore = asyncio.Semaphore(settings.MAX_CONCURRENT_PRODUCTS)

    async def limited_process(product):
        async with semaphore:
            return await process_single_product(product, str(output_dir), premium=premium)

    results = list(await asyncio.gather(*[limited_process(p) for p in products]))

    # Generate Excel and ZIP
    print("\n" + "=" * 60)
    print("Generating enriched Excel...")
    excel_out = str(output_dir / "enriched_products.xlsx")
    create_enriched_excel(results, excel_out)

    print("Creating images ZIP...")
    zip_out = str(output_dir / "generated_images.zip")
    create_zip_from_output(str(output_dir), zip_out)

    # Summary
    elapsed = time.time() - start_time
    successful = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] == "failed")
    total_cost = sum(r["cost_usd"] for r in results)

    print("\n" + "=" * 60)
    print("DONE!")
    print(f"  Time:       {elapsed:.0f}s")
    print(f"  Success:    {successful}/{len(results)}")
    if failed:
        print(f"  Failed:     {failed}/{len(results)}")
        for r in results:
            if r["status"] == "failed":
                print(f"    - Product {r['product_id']}: {r['error']}")
    print(f"  Cost:       ${total_cost:.2f}")
    print(f"  Excel:      {excel_out}")
    print(f"  Images ZIP: {zip_out}")
    print(f"  Output dir: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
