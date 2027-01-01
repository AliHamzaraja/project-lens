# Document summaries

In Ask, open a file or apply a selection. Expand **Document summary** and choose **Generate summary**. Each file gets its own list of up to six cited excerpts. Click a page or image to check the original. Switching documents or reloading clears the summary. It is separate from chat history and exports.

With Generate with Ollama checked, the selected Ask model chooses excerpt numbers from a bounded sample of extracted text. Project Lens ignores model-authored prose and assembles results from the original extracted text and page numbers. The model can miss context or choose unhelpful excerpts. Always check OCR names, dates, and amounts. A partial coverage warning means pages were skipped or text was sampled or split.

With generation off, the server selects local excerpts using the opening text and common factual cues. It also uses this fallback if Ollama fails to supply any usable IDs. Opening saved files may still require the configured embedding service.

POST /summary accepts one document_id and an optional chat_model (qwen2.5:7b or llama3.2:3b). The browser processes files sequentially. The endpoint reads extracted pages directly, independently of search ranking. No new dependencies.

## Manual checks

- Select Northbank_Order.jpg and Northbank_Payment.png. Check each citation opens its own image. Check that the order lists Mia Chen and six drafting tables, and the invoice shows $1,275.00 due March 15, 2027.
- Switch to Northbank_Scan.pdf. Confirm the prior summary disappears and page citations open the corresponding pages.
- Uncheck Generate with Ollama and regenerate. Verify local mode and confirm the chat history is unchanged.

## Fields and mixed files

Recognized statements can appear as labeled values. Each value keeps the original image or page citation. Unrecognized passages remain excerpts. Selected pages are grouped in page order. A fictional OCR sample banner is shown once as a note.

A mixed label requires different supported types on separate pages. The label is an estimate. Regenerate a summary after upgrading to refresh existing labels without deleting files or chats.
