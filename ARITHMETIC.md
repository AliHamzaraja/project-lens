# PDF arithmetic in v2.3 development

The Birch Loop trial exposed a gap. Both systems returned the source counts instead of their difference. Literal number validation rejects a difference absent from the PDF. The earlier export did not record the first attempts, so their exact failure causes are unknown.

Ask with generation enabled can calculate a total, absolute difference, directional difference or percentage change from one paired statement. For example, given "We recorded 24 visits in April and 36 in May.", try "How many more visits in May than April?" or "What was the percentage change in visits from April to May?" The app cites the passage and skips chat generation. Search-only still returns passages.

Compare calls each model independently. For a matched calculation the model computes the number independently. Automatic requests only a numeric result, allowing null for unsupported questions. The app attaches the passage ID of the matched pair only after numerical equality. Model selects also requires the model to supply the passage ID. The app adds the percent sign for percentage changes. The Python check appears separately and is never sent to either model. A checked answer must match the result and the selected passage ID. A wrong number, format error or mismatched citation triggers one more numeric attempt. An explicit abstention stops immediately. The CSV separates the first failure from the final outcome. Earlier runs returned quotes containing only inputs. Rate those partial. A successful check confirms arithmetic for the matched pair, not all context in the PDF.

The CSV adds retry_reason, outcome_reason, python_check and arithmetic_citation_mode. For verified results citation_assigned_by records backend or model. The Python check is a separate reference, never a substitute model answer. A blank retry_reason means no recorded validation retry. Reasons describe checks, not model intent. No additional raw responses are stored.

## Limits

The calculator recognizes a small set of English question forms with one-word labels and a shared count noun. It needs nonnegative integer counts in one coordinated statement in the retrieved text. It skips conflicting matching pairs, zero percentage baselines and reversed directional premises. Percent changes use the first named label as baseline and round to two decimal places. Other wording, tables, conversions, multiple periods or separate sentences may go through normal generation. Matching cannot rule out all ambiguity, forecasts or revisions elsewhere in a document. Review the citation.
