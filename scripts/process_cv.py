import os
import json
import tempfile
import requests
import io
from pathlib import Path
from typing import Union, Literal

from PIL import Image, ImageOps
import fitz  # PyMuPDF – used by pdf_to_images
from groq import Groq

# --------------------------------------------------------------------------- #
# 1. Load the Groq API key and OCR.space API key (environment variable or .env)
# --------------------------------------------------------------------------- #
try:
    from dotenv import load_dotenv
    load_dotenv()  # <-- reads .env in the project root
except Exception:
    pass

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OCR_SPACE_API_KEY = os.getenv("OCR_SPACE_API_KEY", "guest")  # Free tier uses 'guest' key
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Set it in the environment or in a .env file.\n"
        "Example .env:\nGROQ_API_KEY=gsk_..."
    )

# Configure the SDK **once**
client = Groq(api_key=GROQ_API_KEY)

# Use a Groq-compatible model
MODEL = "llama-3.3-70b-versatile"

# --------------------------------------------------------------------------- #
# 2. Image preprocessing
# --------------------------------------------------------------------------- #
def _prep_image(
    img: Image.Image, max_side: int = 2400, use_autocontrast: bool = True
) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if use_autocontrast:
        img = ImageOps.autocontrast(img, cutoff=1)  # Enhances contrast for better OCR

    w, h = img.size
    scale = max(w, h) / max_side if max(w, h) > max_side else 1.0
    if scale > 1.0:
        img = img.resize((int(w / scale), int(h / scale)), Image.LANCZOS)
    return img

# --------------------------------------------------------------------------- #
# 3. OCR a single image using OCR.space → Text
# --------------------------------------------------------------------------- #
def ocr_image(image_path: Union[Path, str]) -> str:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Preprocess the image with adjusted parameters
    img = _prep_image(Image.open(image_path), max_side=1200)  # Reduced max_side for testing

    # Convert image to bytes for OCR.space API
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="PNG")
    img_bytes = img_byte_arr.getvalue()

    # OCR.space API endpoint
    url = "https://api.ocr.space/parse/image"
    payload = {
        "apikey": OCR_SPACE_API_KEY,
        "language": "eng",  # Hardcoded to English
        "isOverlayRequired": False,
        "scale": True,
        "OCREngine": 2,  # Use Engine 2 for better accuracy
    }
    files = [("file", ("image.png", img_bytes, "image/png"))]
    # Removed explicit Content-Type header to let requests handle it with files
    response = requests.post(url, files=files, data=payload, timeout=30)  # Added timeout

    # Enhanced debug output
    print(f"OCR.space Response Status: {response.status_code}")
    print(f"Request Headers: {response.request.headers}")
    print(f"Raw Response: {response.text}")
    print(f"Content Length: {len(response.text)}")

    # Safely parse JSON with detailed error handling
    try:
        result = response.json()
    except ValueError as e:
        raise RuntimeError(f"Failed to parse OCR.space response as JSON. Raw response: '{response.text}'") from e

    if response.status_code != 200:
        raise RuntimeError(f"OCR.space API error: Status {response.status_code}, Response: {response.text}")
    if not result.get("IsSuccessful"):
        error_msg = result.get("ErrorMessage", "No specific error message provided")
        raise RuntimeError(f"OCR.space error: {error_msg}")

    # Check if ParsedResults exists before accessing
    if "ParsedResults" not in result or not result["ParsedResults"]:
        raise RuntimeError("OCR.space error: No text extracted from image")
    extracted_text = result["ParsedResults"][0]["ParsedText"]

    return extracted_text

# --------------------------------------------------------------------------- #
# 4. OCR a multi-page PDF → list of raw text pages
# --------------------------------------------------------------------------- #
def ocr_pdf_pages_to_text(
    pdf_path: Union[Path, str],
    output_img_dir: Union[Path, str],
    start_page: int,
    end_page: int,
    *,
    dpi: int = 400,  # Increased default dpi for better resolution
    fmt: Literal["png", "jpg"] = "png",
    max_side: int = 1200,  # Reduced default max_side for testing
) -> list[str]:
    from scripts.pdf_to_images import pdf_to_images  # late import – avoids circular issues

    pdf_path = Path(pdf_path)
    output_img_dir = Path(output_img_dir)

    img_paths = pdf_to_images(
        pdf_path=pdf_path,
        output_folder=output_img_dir,
        start_page=start_page,
        end_page=end_page,
        dpi=dpi,
        fmt=fmt,
        overwrite=False,
    )

    text_pages: list[str] = []
    for p in img_paths:
        img = _prep_image(Image.open(p), max_side=max_side)

        # Convert image to bytes for OCR.space API
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format="PNG")
        img_bytes = img_byte_arr.getvalue()

        # OCR.space API endpoint
        url = "https://api.ocr.space/parse/image"
        payload = {
            "apikey": os.getenv("OCR_SPACE_API_KEY"),
            "language": "eng",  # Hardcoded to English
            "isOverlayRequired": False,
            "scale": True,
            "OCREngine": 2,
        }
        headers = {
            "Content-Type": "multipart/form-data",
        }
        files = [("file", ("image.png", img_bytes, "image/png"))]
        # Removed explicit Content-Type header to let requests handle it with files
        response = requests.post(url, files=files, data=payload, headers=headers,timeout=30)  # Added timeout

        # Enhanced debug output
        print(f"OCR.space Response Status: {response.status_code}")
        print(f"Request Headers: {response.request.headers}")
        print(f"Raw Response: {response.text}")
        print(f"Content Length: {len(response.text)}")

        # Safely parse JSON with detailed error handling
        try:
            result = response.json()
        except ValueError as e:
            raise RuntimeError(f"Failed to parse OCR.space response as JSON. Raw response: '{response.text}'") from e

        if response.status_code != 200:
            raise RuntimeError(f"OCR.space API error: Status {response.status_code}, Response: {response.text}")
        if not result.get("IsSuccessful"):
            error_msg = result.get("ErrorMessage", "No specific error message provided")
            raise RuntimeError(f"OCR.space error: {error_msg}")

        # Check if ParsedResults exists before accessing
        if "ParsedResults" not in result or not result["ParsedResults"]:
            raise RuntimeError("OCR.space error: No text extracted from image")
        extracted_text = result["ParsedResults"][0]["ParsedText"]

        text_pages.append(extracted_text)
    return text_pages

# --------------------------------------------------------------------------- #
# 5. Full pipeline: PDF → Text → **skills list**
# --------------------------------------------------------------------------- #
def extract_skills_from_pdf(
    pdf_path: Union[Path, str],
    dpi: int = 400,  # Increased default dpi for better resolution
    fmt: Literal["png", "jpg"] = "png",
    max_side: int = 1200,  # Reduced default max_side for testing
) -> list[str]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Determine total pages
    doc = fitz.open(pdf_path)
    total = len(doc)
    doc.close()

    # OCR every page (temporary folder is auto-cleaned)
    with tempfile.TemporaryDirectory() as tmpdir:
        text_pages = ocr_pdf_pages_to_text(
            pdf_path=pdf_path,
            output_img_dir=tmpdir,
            start_page=1,
            end_page=total,
            dpi=dpi,
            fmt=fmt,
            max_side=max_side,
        )

    full_text = "\n\n".join(text_pages)

    # ------------------------------------------------------------------- #
    # 5b. Extract skills – **no stop_sequences**, pure JSON output
    # ------------------------------------------------------------------- #
    system_prompt = "You are a CV skills extractor specialized in English resumes."
    user_prompt = (
        "From the text below, return **only** a JSON array of skill strings. "
        "Include programming languages, tools, frameworks, soft skills, certifications, etc. "
        "Do **not** add anything that is not explicitly mentioned. "
        "No duplicates, preserve order of first appearance.\n"
        "Example: [\"Python\", \"Docker\", \"Teamwork\"]\n\n"
        "Text:\n"
        + full_text
    )

    resp = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=MODEL,
        temperature=0.0,
        max_tokens=4096,
    )
    raw = resp.choices[0].message.content.strip()

    # Defensive JSON parsing
    try:
        skills = json.loads(raw)
        if not (isinstance(skills, list) and all(isinstance(s, str) for s in skills)):
            raise ValueError
    except Exception:
        skills = []  # fallback – caller will receive an empty list

    return skills