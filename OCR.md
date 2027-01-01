# Scanned PDFs and photos

Project Lens can read printed English on PDF pages where the normal extractor returns no text. A document can combine searchable and scanned pages. Original files and page numbers stay intact. The source passage shows an OCR warning so you can compare the transcription with the original. Check names, amounts and dates carefully.

## Local setup

Install Poppler and Tesseract with English language data. On macOS with Homebrew, run `brew install poppler tesseract`. Check `pdftoppm -v` and `tesseract --list-langs` for the English model (`eng`). From the project environment run:

```sh
LENS_OCR=1 DOCUMENT_DIR=./data/v29/library python -m uvicorn app:app --host 127.0.0.1 --port 8009
```

This example uses keyword retrieval. Add EMBED_MODEL=embeddinggemma and CHAT_MODEL=qwen2.5:7b with Ollama running to use local models. For Docker, run:

```sh
docker build --target ocr -t project-lens:ocr-dev .
docker run --rm -p 127.0.0.1:8009:8000 project-lens:ocr-dev
```

The OCR image enables the tools by default. The standard and neural images keep their existing dependencies. The Docker example uses a temporary library. For the offline unit suite leave LENS_OCR unset and run `python -m unittest`.

## Behavior and limits

- The server flag defaults to off. GET /retrieval-options reports ocr as off, missing or ready based on the flag and executable availability. Language data is checked by Tesseract at runtime.
- Each page without embedded text counts against a 20-page OCR budget, including blank pages. The usual 10 MB, 100-page and passage limits still apply. Processing uses a grayscale raster with a longest side of 2400 pixels, up to 20 seconds per command and a 120-second document deadline from the first OCR attempt. At most two OCR tasks run per server process. Split long scans into smaller PDFs.
- Upload responses include ocr_pages and skipped page numbers. Saved metadata reflects the last indexing pass. Reopening after restart can rerun OCR from the original. Keep the tools enabled for saved scans. Reupload to refresh previously skipped pages after enabling OCR.
- OCR runs locally. Handwriting recognition, table layout recovery and pages with an existing partial text layer are outside this first version. A header alone can prevent OCR fallback. Empty OCR output is skipped. A failed OCR process stops the upload.

## JPEG and PNG uploads

Install the Python dependencies with `python -m pip install -r requirements.txt`. Start the server with LENS_OCR=1 and both OCR tools installed. Choose **Upload files** and select a printed English document saved as a JPG, JPEG or PNG. The saved library also accepts mixed selections of images and PDFs. Export HEIC photos to JPEG first.

Each image counts as one page for search, answers and exports. The UI identifies image links separately. Library downloads return the original bytes, including any embedded metadata. OCR processes a temporary copy with EXIF orientation applied, transparency flattened onto white and the longest side limited to 3000 pixels. Tesseract reads the text locally. This feature cannot interpret objects or scenes.

Use still images up to 10 MB and 20 megapixels, with no side over 12,000 pixels. Crop or resize larger phone photos. A clear, flat, well-lit view of the text works best. Compare names and amounts with the original before relying on them.
