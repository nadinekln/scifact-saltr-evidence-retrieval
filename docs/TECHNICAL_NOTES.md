# Technical notes and provenance

## What was available in the uploaded archive

- `common.py`: ranking fusion, query features, NDCG helper, and soft-label logistic regression helpers.
- `evaluate.py`: ranx-based information-retrieval evaluation.
- `TP_RI_SciFact_final (1).ipynb`: complete experimental notebook.
- `s2_meta.json`: bibliographic metadata keyed by SciFact document ID.
- `backup_final (1).zip`: archived metrics, test runs, split definitions, HNSW statistics, RAG outputs, judge outputs, and figures.
- `Rapport_TPFinal.pdf`: inspected for experiment interpretation, then excluded from the delivered repository as requested.

## Important scope boundary

The original archive does not include the SciFact corpus text or trained model checkpoints/indexes. `runs_test.json` contains document IDs and retrieval scores; `s2_meta.json` adds available bibliographic metadata but not abstract text. The Streamlit app therefore offers real browsing of stored results, not a claim-to-new-documents inference endpoint.

## Metric interpretation

The test metric table shows:
- Highest nDCG@10: LTR + cross-encoders = 0.8494.
- SALTR nDCG@10 = 0.8416.
- Highest Recall@5: SALTR = 0.8882.
- Highest Recall@10: SALTR = 0.9436.

The source analysis reports p = 0.1359 for the paired comparison between SALTR and LTR + cross-encoders, and therefore does not support claiming a statistically significant nDCG@10 difference between them.

## Improvements made in the packaged project

- Added a modular Python package for loading artifacts, inspecting archived rankings, and analyzing benchmark metrics.
- Added a polished Streamlit application with benchmark, claim, and RAG audit views.
- Preserved the full research notebook while translating its Markdown headings and removing saved cell outputs.
- Added tests for ranking utilities and evaluation helpers.
- Added documentation that explicitly distinguishes archived experiment outputs from live model inference.
- Excluded the PDF report and personal names/group identifiers from the repository.
