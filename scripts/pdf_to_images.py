from pathlib import Path
import fitz  
from typing import Literal

def pdf_to_images(
    pdf_path: str | Path,
    output_folder: str | Path,
    start_page: int,
    end_page: int,
    *,
    dpi: int = 300,
    fmt: Literal["png", "jpg"] = "png",
    overwrite: bool = False
) -> list[Path]:
    pdf_path = Path(pdf_path)
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    image_paths: list[Path] = []
    with fitz.open(pdf_path) as doc:
        n = doc.page_count
        sp = max(1, start_page)
        ep = min(end_page, n)
        if sp > ep:
            raise ValueError(f"Invalid range: {start_page}-{end_page} for PDF with {n} pages")

        for pno in range(sp - 1, ep):  
            page = doc.load_page(pno)
            pix = page.get_pixmap(
                dpi=dpi,
                colorspace=fitz.csRGB,  
                alpha=False             
            )
            img_path = out_dir / f"{pdf_path.stem}_p{pno+1}.{fmt}"
            if img_path.exists() and not overwrite:
                image_paths.append(img_path)
                continue

            pix.save(str(img_path))
            image_paths.append(img_path)

    print(f"[PDF->IMG] Saved {len(image_paths)} images to {out_dir}")
    return image_paths