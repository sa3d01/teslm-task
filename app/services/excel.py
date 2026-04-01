"""Excel processing service: Reads product images from Excel, writes enriched output."""

import io
import json
import shutil
import tempfile
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XlImage
from PIL import Image

from app.config import get_settings


def extract_products_from_excel(file_bytes: bytes) -> list[dict]:
    """Extract product images from an uploaded Excel file.

    Supports two formats:
    1. Excel with embedded images — extracts images from the sheet
    2. Excel with image file paths/URLs in a column

    Returns list of dicts: [{product_id, image_path, product_name (if available)}]
    """
    tmp_dir = tempfile.mkdtemp(prefix="teslm_")
    wb = load_workbook(io.BytesIO(file_bytes))
    ws = wb.active
    products = []

    # Check if there are embedded images
    if ws._images:
        for idx, img in enumerate(ws._images, start=1):
            img_data = img._data()
            img_path = Path(tmp_dir) / f"product_{idx}.png"
            img_path.write_bytes(img_data)
            # Try to get product name from same row (optional — may not exist)
            name = None
            if img.anchor and hasattr(img.anchor, '_from'):
                row = img.anchor._from.row + 1
                for col in range(1, ws.max_column + 1):
                    cell_val = ws.cell(row=row, column=col).value
                    if cell_val and isinstance(cell_val, str) and not cell_val.startswith(("http", "/")):
                        name = cell_val
                        break
            products.append({
                "product_id": idx,
                "image_path": str(img_path),
                "product_name": name,  # None if image-only sheet
            })
    else:
        # Fallback: look for columns with image paths
        headers = [str(ws.cell(row=1, column=c).value or "").lower() for c in range(1, ws.max_column + 1)]
        img_col = None
        name_col = None
        for i, h in enumerate(headers):
            if any(k in h for k in ["image", "img", "photo", "picture", "صورة"]):
                img_col = i + 1
            if any(k in h for k in ["name", "product", "title", "اسم", "منتج"]):
                name_col = i + 1

        if img_col is None:
            img_col = 1  # Default to first column

        for row in range(2, ws.max_row + 1):
            cell_val = ws.cell(row=row, column=img_col).value
            if not cell_val:
                continue
            name = ws.cell(row=row, column=name_col).value if name_col else None
            products.append({
                "product_id": row - 1,
                "image_path": str(cell_val),  # Could be a path or URL
                "product_name": name,
            })

    return products


def create_sample_excel_from_images(image_dir: str, output_path: str) -> str:
    """Create a sample Excel file with embedded images from a directory.

    Mimics the real supplier format: only images, no product names or metadata.
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Products"

    ws.column_dimensions["A"].width = 30

    image_dir = Path(image_dir)
    row = 1
    for product_folder in sorted(image_dir.iterdir()):
        if product_folder.is_dir() and not product_folder.name.startswith("."):
            # Find image file in folder
            img_files = list(product_folder.glob("*.png")) + list(product_folder.glob("*.jpg"))
            if not img_files:
                continue

            img_path = img_files[0]

            # Resize image for Excel embedding
            pil_img = Image.open(img_path)
            pil_img.thumbnail((250, 250))
            resized_path = image_dir / f"_temp_{row}.png"
            pil_img.save(resized_path)

            xl_img = XlImage(str(resized_path))
            xl_img.width = 200
            xl_img.height = 200
            ws.add_image(xl_img, f"A{row}")

            ws.row_dimensions[row].height = 160
            row += 1

    wb.save(output_path)

    # Clean up temp files
    for f in image_dir.glob("_temp_*.png"):
        f.unlink()

    return output_path


def _resize_for_excel(image_path: str, max_size: int = 250) -> str | None:
    """Resize an image for Excel embedding. Returns path to resized temp file."""
    try:
        img = Image.open(image_path)
        img.thumbnail((max_size, max_size))
        tmp = Path(image_path).parent / f"_xl_{Path(image_path).stem}.png"
        img.save(str(tmp))
        return str(tmp)
    except Exception:
        return None


def create_enriched_excel(products: list[dict], output_path: str) -> str:
    """Create the enriched Excel output file with embedded product images."""
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "Enriched Products"

    # Header styling
    header_font = Font(bold=True, size=11, color="FFFFFF")
    header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    headers = [
        "#",
        "Original Image",
        "Product Name (EN)",
        "اسم المنتج (AR)",
        "Description (English)",
        "وصف المنتج (Arabic)",
        "Specifications",
        "Scene 1 (In-Use)",
        "Scene 2 (Lifestyle)",
        "Scene 3 (Hero)",
        "White Background",
        "No Background",
        "Status",
    ]
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border

    # Column widths
    col_widths = {
        1: 6,     # #
        2: 30,    # Original Image
        3: 22,    # Product Name EN
        4: 22,    # Product Name AR
        5: 50,    # English desc
        6: 50,    # Arabic desc
        7: 40,    # Specs
        8: 30,    # Scene 1
        9: 30,    # Scene 2
        10: 30,   # Scene 3
        11: 30,   # White BG
        12: 30,   # No BG
        13: 12,   # Status
    }
    for col_num, width in col_widths.items():
        col_letter = chr(64 + col_num) if col_num <= 26 else "A" + chr(64 + col_num - 26)
        ws.column_dimensions[col_letter].width = width

    # Row height for header
    ws.row_dimensions[1].height = 30

    IMG_SIZE = 200  # pixels for embedded images
    ROW_HEIGHT = 160  # Excel row height in points

    temp_files = []

    for row_idx, product in enumerate(products, start=2):
        ws.row_dimensions[row_idx].height = ROW_HEIGHT
        images = product.get("generated_images", [])

        # --- Column 1: Product ID (incremental) ---
        ws.cell(row=row_idx, column=1, value=row_idx - 1)
        ws.cell(row=row_idx, column=1).alignment = Alignment(horizontal="center", vertical="center")
        ws.cell(row=row_idx, column=1).font = Font(bold=True)

        # --- Column 2: Original Image ---
        orig_path = None
        for img_path in images:
            candidate = Path(img_path).parent / "original.png"
            if candidate.exists():
                orig_path = str(candidate)
                break
        if orig_path:
            resized = _resize_for_excel(orig_path, IMG_SIZE)
            if resized:
                temp_files.append(resized)
                xl_img = XlImage(resized)
                xl_img.width = IMG_SIZE
                xl_img.height = IMG_SIZE
                ws.add_image(xl_img, f"B{row_idx}")

        # --- Column 3: Product Name (English) ---
        specs = product.get("specifications", {})
        product_name_en = product.get("product_name", "")
        if isinstance(specs, dict):
            product_name_en = specs.get("product_name", product_name_en)
        ws.cell(row=row_idx, column=3, value=product_name_en)
        ws.cell(row=row_idx, column=3).alignment = Alignment(vertical="center", wrap_text=True)
        ws.cell(row=row_idx, column=3).font = Font(bold=True, size=11)

        # --- Column 4: Product Name (Arabic) ---
        product_name_ar = ""
        if isinstance(specs, dict):
            product_name_ar = specs.get("product_name_ar", "")
        ws.cell(row=row_idx, column=4, value=product_name_ar)
        ws.cell(row=row_idx, column=4).alignment = Alignment(
            vertical="center", wrap_text=True, readingOrder=2
        )
        ws.cell(row=row_idx, column=4).font = Font(bold=True, size=11)

        # --- Column 5: English Description ---
        ws.cell(row=row_idx, column=5, value=product.get("description_en", ""))
        ws.cell(row=row_idx, column=5).alignment = Alignment(vertical="top", wrap_text=True)

        # --- Column 6: Arabic Description ---
        ws.cell(row=row_idx, column=6, value=product.get("description_ar", ""))
        ws.cell(row=row_idx, column=6).alignment = Alignment(
            vertical="top", wrap_text=True, readingOrder=2  # RTL
        )

        # --- Column 7: Specifications ---
        if isinstance(specs, dict):
            spec_lines = []
            labels = {
                "product_name": "Product Name",
                "product_name_ar": "اسم المنتج",
                "category": "Category",
                "estimated_dimensions": "Dimensions",
                "estimated_weight": "Weight",
                "material": "Material",
                "color": "Color",
                "key_features": "Features",
                "suitable_for": "Suitable For",
                "package_contents": "Package Contents",
            }
            for k, v in specs.items():
                label = labels.get(k, k.replace("_", " ").title())
                if isinstance(v, list):
                    v = ", ".join(str(item) for item in v)
                elif isinstance(v, str) and v.startswith("["):
                    try:
                        import ast
                        parsed = ast.literal_eval(v)
                        if isinstance(parsed, list):
                            v = ", ".join(str(item) for item in parsed)
                    except Exception:
                        pass
                spec_lines.append(f"{label}:  {v}")
            specs_text = "\n".join(spec_lines)
        else:
            specs_text = str(specs)
        ws.cell(row=row_idx, column=7, value=specs_text)
        ws.cell(row=row_idx, column=7).alignment = Alignment(vertical="top", wrap_text=True)

        # --- Columns 8-12: Generated Images ---
        image_col_map = {
            "premium_scene_1": 8,
            "premium_scene_2": 9,
            "premium_scene_3": 10,
            "white_background": 11,
            "no_background": 12,
        }
        for img_path in images:
            stem = Path(img_path).stem
            col_num = image_col_map.get(stem)
            if col_num and Path(img_path).exists():
                resized = _resize_for_excel(img_path, IMG_SIZE)
                if resized:
                    temp_files.append(resized)
                    xl_img = XlImage(resized)
                    xl_img.width = IMG_SIZE
                    xl_img.height = IMG_SIZE
                    col_letter = chr(64 + col_num)
                    ws.add_image(xl_img, f"{col_letter}{row_idx}")

        # --- Column 13: Status ---
        status = product.get("status", "")
        ws.cell(row=row_idx, column=13, value=status)
        ws.cell(row=row_idx, column=13).alignment = Alignment(horizontal="center", vertical="center")
        if status == "success":
            ws.cell(row=row_idx, column=13).font = Font(color="008000", bold=True)
        elif status == "failed":
            ws.cell(row=row_idx, column=13).font = Font(color="FF0000", bold=True)

        # Apply borders to all cells
        for col in range(1, len(headers) + 1):
            ws.cell(row=row_idx, column=col).border = thin_border

    # Add Specifications sheet — proper table per product
    ws_specs = wb.create_sheet("Specifications")
    spec_header_font = Font(bold=True, size=11, color="FFFFFF")
    spec_header_fill = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
    spec_label_fill = PatternFill(start_color="D6E4F0", end_color="D6E4F0", fill_type="solid")
    spec_label_font = Font(bold=True, size=10)
    ws_specs.column_dimensions["A"].width = 25
    ws_specs.column_dimensions["B"].width = 55

    spec_row = 1
    spec_labels = {
        "product_name": "Product Name",
        "product_name_ar": "اسم المنتج",
        "category": "Category",
        "estimated_dimensions": "Dimensions",
        "estimated_weight": "Weight",
        "material": "Material",
        "color": "Color",
        "key_features": "Features",
        "suitable_for": "Suitable For",
        "package_contents": "Package Contents",
    }

    for product in products:
        specs = product.get("specifications", {})
        if not isinstance(specs, dict) or not specs:
            continue

        # Product title row (merged)
        product_name = product.get("product_name", f"Product {product.get('product_id', '')}")
        title_cell = ws_specs.cell(row=spec_row, column=1, value=product_name)
        title_cell.font = spec_header_font
        title_cell.fill = spec_header_fill
        ws_specs.merge_cells(start_row=spec_row, start_column=1, end_row=spec_row, end_column=2)
        val_cell = ws_specs.cell(row=spec_row, column=2)
        val_cell.fill = spec_header_fill
        spec_row += 1

        # Spec rows
        for k, v in specs.items():
            label = spec_labels.get(k, k.replace("_", " ").title())
            # Clean lists
            if isinstance(v, list):
                v = ", ".join(str(item) for item in v)
            elif isinstance(v, str) and v.startswith("["):
                try:
                    import ast
                    parsed = ast.literal_eval(v)
                    if isinstance(parsed, list):
                        v = ", ".join(str(item) for item in parsed)
                except Exception:
                    pass

            label_cell = ws_specs.cell(row=spec_row, column=1, value=label)
            label_cell.font = spec_label_font
            label_cell.fill = spec_label_fill
            label_cell.border = thin_border
            label_cell.alignment = Alignment(vertical="center")

            val_cell = ws_specs.cell(row=spec_row, column=2, value=str(v))
            val_cell.border = thin_border
            val_cell.alignment = Alignment(vertical="center", wrap_text=True)
            spec_row += 1

        spec_row += 1  # blank row between products

    wb.save(output_path)

    # Clean up temp resized images
    for f in temp_files:
        try:
            Path(f).unlink()
        except Exception:
            pass

    return output_path


def create_zip_from_output(output_dir: str, zip_path: str) -> str:
    """Create a ZIP file of all generated images."""
    shutil.make_archive(zip_path.replace(".zip", ""), "zip", output_dir)
    return zip_path
