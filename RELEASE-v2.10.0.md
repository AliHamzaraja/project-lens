# Project Lens v2.10.0 — Multi-format search, saved collections and live drafts

Search a Word order, a Markdown schedule and plain-text inspection notes together. Save the selection as a collection and return to the same files and chat history later.

## What changed

- Upload DOCX, UTF-8 TXT, MD and Markdown files alongside PDFs and supported images. Section citations open the extracted text. PDF citations still point to pages.
- Save, reopen, rename and update collections in the local document library. Removing a collection leaves files and chats intact.
- In Ask, enable **Preview live draft** to see Ollama text as it arrives. The draft can change during citation checks. Only the final result goes into chat history. Direct excerpts and calculations may skip the preview.
- Summaries show cleaner Markdown headings and structured inspection and budget details. Document labels are estimates based on the extracted text.

## Upgrade

Keep your existing storage paths. Back up the library with the server stopped before upgrading. Project Lens adds collection tables when it opens the SQLite library. No re-upload is required. Keep the server on localhost because the library is shared by everyone who can reach the server.

The standard image supports the new text formats. Use the OCR image for scans and images. Word extraction covers body paragraphs and table cells. Embedded images, headers, footers and page layout are excluded.

Existing JSON endpoints remain available. Streaming clients can use `POST /ask/stream` and `POST /chat/stream` and should wait for the final event before recording an answer.

[Setup and API](https://github.com/AliHamzaraja/project-lens/blob/v2.10.0/README.md) · [Full changes since v2.9.0](https://github.com/AliHamzaraja/project-lens/compare/v2.9.0...v2.10.0)
