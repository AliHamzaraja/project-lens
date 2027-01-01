## Project Lens v2.9.0 — Local OCR and cited summaries

Project Lens can now search English text in scanned PDFs, JPEGs and PNGs alongside text PDFs. Open a citation to check the original image or PDF page.

- Enable local OCR for pages without readable text. Text pages keep their existing extraction path.
- Search across files and see which passages support each answer. Expand the sources for details about files without matches.
- See estimated document types in the library, including mixed files with different types on separate pages.
- Generate a summary in Ask. A local Ollama model selects excerpts, and Project Lens adds the original text and citations. A local fallback works without a chat model.

## Evaluation

On four generated files (six clean English pages), Tesseract 5.5.0 and Poppler 26.05.0 matched 16 of 16 expected field occurrences. Character and word error rates were both zero after whitespace normalization. Two pages repeat the standalone samples in PDF form. This small regression check does not establish accuracy on photographs, handwriting, or degraded scans.

## Getting started

Install Tesseract with English data and Poppler, then start Project Lens with `LENS_OCR=1`. For Docker, build the `ocr` target. Standard and neural images remain separate. Check OCR names, dates and amounts against the original. Summaries are temporary and may omit information.

[OCR setup and benchmark](https://github.com/AliHamzaraja/project-lens/blob/v2.9.0/OCR_EVAL.md) · [Full changes](https://github.com/AliHamzaraja/project-lens/compare/v2.8.0...v2.9.0)
