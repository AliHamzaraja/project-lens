"""Optional local English OCR for scans and standalone images."""
from io import BytesIO
import os
from PIL import Image, ImageOps
import shutil
import subprocess
from threading import BoundedSemaphore
from time import monotonic

from fastapi import HTTPException

MAX_PAGES = 20
_slots = BoundedSemaphore(2)


def status():
    if os.getenv("LENS_OCR") != "1":
        return "off"
    return "ready" if all(shutil.which(cmd) for cmd in ("pdftoppm", "tesseract")) else "missing"


def image_type(raw):
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def prepare_image(raw):
    """Normalize orientation, flatten transparency onto white and strip metadata."""
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > 20_000_000 or max(source.size) > 12000:
                raise HTTPException(413, "Resize the image to at most 20 megapixels and 12,000 pixels per side.")
            if getattr(source, "n_frames", 1) != 1:
                raise HTTPException(422, "Upload a still image instead of an animated PNG.")
            source.thumbnail((3000, 3000), Image.Resampling.LANCZOS)
            oriented = ImageOps.exif_transpose(source)
            gray = oriented.convert("L")
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                gray.paste(255, mask=ImageOps.invert(oriented.convert("RGBA").getchannel("A")))
            gray.info.clear()
            out = BytesIO()
            gray.save(out, format="PNG")
            return out.getvalue()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Choose a smaller image.") from exc
    except (ValueError, OSError, SyntaxError, TypeError, OverflowError) as exc:
        raise HTTPException(422, "Could not read this image. Export it as a still JPEG or PNG.") from exc


def recognize(raw, number, deadline):
    if status() == "off":
        raise HTTPException(422, "Image uploads require local OCR. Start the server with LENS_OCR=1.")
    if status() != "ready":
        raise HTTPException(503, "Local OCR needs Poppler and Tesseract with English data.")
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "Local OCR is busy. Retry the upload shortly.")
    try:
        def run(command, data):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise HTTPException(504, "OCR time limit reached. Try a smaller file.")
            return subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  check=True, timeout=min(20, remaining),
                                  env=dict(os.environ, OMP_THREAD_LIMIT="1")).stdout

        if image_type(raw):
            image = prepare_image(raw)
        else:
            image = run(["pdftoppm", "-f", str(number), "-l", str(number), "-singlefile",
                     "-gray", "-scale-to", "2400", "-"], raw)
        return run(["tesseract", "stdin", "stdout", "-l", "eng", "--dpi", "200"], image).decode().strip()
    except subprocess.TimeoutExpired as error:
        raise HTTPException(504, f"OCR timed out on page {number}. Try a simpler scan.") from error
    except (OSError, subprocess.CalledProcessError, UnicodeError) as error:
        raise HTTPException(503, f"OCR failed on page {number}. Check the file and English OCR installation.") from error
    finally:
        _slots.release()
