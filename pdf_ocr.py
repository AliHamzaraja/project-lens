"""Optional local English OCR for PDF pages without embedded text."""
import os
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


def recognize(raw, number, deadline):
    if status() != "ready":
        raise HTTPException(503, "Local OCR needs Poppler and Tesseract with English data.")
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "Local OCR is busy. Retry the upload shortly.")
    try:
        def run(command, data):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise HTTPException(504, "OCR time limit reached. Try a shorter PDF.")
            return subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  check=True, timeout=min(20, remaining),
                                  env=dict(os.environ, OMP_THREAD_LIMIT="1")).stdout

        image = run(["pdftoppm", "-f", str(number), "-l", str(number), "-singlefile",
                     "-gray", "-scale-to", "2400", "-"], raw)
        return run(["tesseract", "stdin", "stdout", "-l", "eng", "--dpi", "200"], image).decode().strip()
    except subprocess.TimeoutExpired as error:
        raise HTTPException(504, f"OCR timed out on page {number}. Try a simpler scan.") from error
    except (OSError, subprocess.CalledProcessError, UnicodeError) as error:
        raise HTTPException(503, f"OCR failed on page {number}. Check the PDF and English OCR installation.") from error
    finally:
        _slots.release()
