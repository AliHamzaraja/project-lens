# Document types and source coverage

Project Lens estimates a file's type when it builds the search index. Uploads and library listings expose the result as `document_type`. Files saved before this feature have a null label until indexed again. Reupload the same unchanged file to refresh the label while preserving its library ID and chats.

The classifier examines up to 3,000 characters from the first four extracted passages. It looks for English phrases associated with Invoice, Receipt, Order, Report and Contract. Each candidate needs a matching term and at least one supporting cue. Early matches receive an extra point. Ties and weak evidence produce Other. A file gets one label even if it contains several document types.

This is a local rule-based estimate. It uses neither the filename nor a language model. OCR errors, mixed documents and unusual wording can affect the result. Labels never change retrieval, ranking or answer verification.

## Checking a mixed selection

Upload Northbank_Order.jpg and Northbank_Payment.png again. Expect Order and Invoice respectively. With both selected, ask for the total amount due. If only the payment image matches, expand the source passages to see which file had no matching text.

New saved chat turns keep partial matches in a separate `missing` list, also included in JSON and Markdown exports. The direct /ask endpoint retains the original notice in the answer for compatibility. Older saved replies retain their stored text. The interface moves a recognized final notice into source details when the file names match the selection. A complete lack of evidence still appears in the answer.
