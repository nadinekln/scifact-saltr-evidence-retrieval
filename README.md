# SciFact SALTR: Scientific Evidence Retrieval and Confidence-Aware RAG

A research-grade scientific evidence retrieval pipeline for checking scientific claims against the SciFact literature corpus. The project combines lexical retrieval, Transformer bi-encoders, hybrid rank fusion, fine-tuning, cross-encoder reranking, stance-aware Learning to Rank (SALTR), and confidence-aware retrieval-augmented generation (RAG).

> **Scope:** This is an information-retrieval and scientific-literature research prototype. It is not a medical device, clinical decision support tool, or substitute for expert appraisal. A retrieved abstract is evidence to inspect, not proof of a claim.

## Project overview

Given a scientific claim, the experimental pipeline retrieves candidate paper abstracts, ranks them by evidence relevance, estimates whether abstracts support/refute/are neutral toward the claim, and can generate a cited synthesis when its confidence policy permits. The experiments use SciFact through BEIR.

The main contribution is **SALTR (Stance-Aware Learning-To-Rank)**: a LambdaMART ranker that combines lexical, dense, fine-tuned, cross-encoder, and NLI-derived features. The NLI stance signal is designed to help distinguish evidence that supports a claim from evidence that discusses the same topic but contradicts it.

## Reported results

The supplied experiment artifacts report the following held-out test metrics over 300 claims:

| System | Recall@5 | Recall@10 | Recall@50 | Precision@5 | Precision@10 | MRR@10 | MAP | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7284 | 0.7740 | 0.8657 | 0.1580 | 0.0850 | 0.6186 | 0.6132 | 0.6519 |
| BGE | 0.8204 | 0.8709 | 0.9443 | 0.1833 | 0.0983 | 0.7069 | 0.7009 | 0.7421 |
| BGE fine-tuned | 0.8778 | 0.9342 | 0.9743 | 0.1953 | 0.1053 | 0.7842 | 0.7754 | 0.8155 |
| RRF rerankers | 0.8591 | 0.9386 | 0.9760 | 0.1907 | 0.1053 | 0.7643 | 0.7562 | 0.8014 |
| LTR + cross-encoders | **0.8841** | 0.9352 | 0.9727 | 0.1967 | 0.1050 | **0.8273** | **0.8215** | **0.8494** |
| SALTR (NLI stance) | 0.8882 | **0.9436** | 0.9727 | **0.1980** | **0.1060** | 0.8123 | 0.8084 | 0.8416 |

**Interpretation matters:** LTR + cross-encoders has the highest reported test nDCG@10 (0.8494); SALTR obtains the highest reported Recall@5 and Recall@10 (0.8882 and 0.9436). The source analysis reports that the nDCG@10 difference between these two variants is not statistically significant (paired comparison p = 0.1359). It would be inaccurate to claim SALTR is the best system on every metric.

The test candidate pool contains 330 of 339 judged-relevant documents (97.3% coverage), which limits the maximum possible recall of downstream rerankers. Precision@k is also constrained by the low average number of judged relevant abstracts per claim (about 1.13).

## Pipeline

1. **BM25 baseline** using `rank_bm25`.
2. **Dense retrieval** using MiniLM, MPNet, E5, BGE, and GTE bi-encoders.
3. **Approximate nearest-neighbour search** using HNSW, compared with exact similarity search.
4. **Hybrid fusion** using Reciprocal Rank Fusion and a training-selected lexical weight.
5. **Bi-encoder fine-tuning** using MultipleNegativesRankingLoss and hard negatives.
6. **Cross-encoder reranking** over a top-50 candidate pool.
7. **SALTR** LambdaMART ranking using 27 candidate-level features, including NLI stance.
8. **Confidence-aware RAG** with answer / qualified answer / abstain states and cited sources.

## Repository structure

```text
clinical-ir-saltr/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── app/
│   └── streamlit_app.py
├── src/
│   └── clinical_ir/
│       ├── __init__.py
│       ├── artifacts.py
│       ├── analysis.py
│       ├── common.py
│       ├── evaluation.py
│       └── retrieval.py
├── data/
│   ├── experiments/
│   │   ├── results_test_metrics.csv
│   │   ├── results_train_cv.csv
│   │   ├── runs_test.json
│   │   ├── rag_answers.jsonl
│   │   ├── rag_judge.jsonl
│   │   ├── split.json
│   │   ├── stats_hnsw.json
│   │   └── analysis tables
│   └── metadata/
│       └── s2_meta.json
├── figures/
├── research/
│   └── pipeline_reproduction.ipynb
├── tests/
└── docs/
```

## Quick start: Streamlit results explorer

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app provides:
- **Overview:** dataset and experiment snapshot, key metrics, and nDCG@10 comparison.
- **Benchmark:** full held-out metrics and train-CV/test comparison.
- **Claim explorer:** inspect stored test rankings by query ID and retrieval system.
- **RAG audit:** inspect the supplied historical RAG outputs and judge records.
- **Methodology:** pipeline description, caveats, and reproduction requirements.

### Important application boundary

The uploaded archive contains stored ranking runs, claim-level RAG outputs, evaluation tables, and bibliographic metadata. It does **not** contain the full SciFact abstract corpus or trained model/index checkpoints. Therefore the packaged Streamlit app is a functional **archived-results explorer**, not a live arbitrary-claim retrieval service. The claim explorer displays document IDs, scores, and available metadata; it does not fabricate missing abstracts.

## Reproduce the research pipeline

Open `research/pipeline_reproduction.ipynb` in Jupyter or Google Colab. The notebook contains the original training/evaluation workflow with English section headings and cleaned notebook outputs. It downloads SciFact through BEIR and installs/uses the retrieval and model libraries specified in the notebook.

The full reproduction is compute-intensive and may require a CUDA GPU, model downloads, external API access for the Groq generation stage, and sufficient provider rate limits. Set the relevant API key in an environment variable or notebook secret; never commit credentials.

Typical notebook dependencies are listed in `requirements.txt`. Some versions may need pinning to match the original runtime.

## Evaluation and validation

The project uses the `ranx` evaluation package in the research notebook and includes helper functions for:
- Recall@k and Precision@k
- MRR@10
- MAP
- nDCG@10
- a diagnostic P@10 ceiling based on the qrels

Run unit tests:

```bash
pip install pytest
pytest -q
```

Run the utility self-checks:

```bash
python src/clinical_ir/common.py
python src/clinical_ir/evaluation.py
```

The Streamlit interface reads the committed experiment artifacts. It does not rerun model inference or recompute benchmark metrics on launch.

## RAG and confidence policy

The archived RAG outputs were generated using a Groq-hosted `openai/gpt-oss-120b` model through LangChain. The original experiment used a confidence model based on the top SALTR scores to choose among:
- `answered`
- `reserved` (qualified answer)
- `insufficient` (abstention)

The supplied RAG audit contains a 30-claim generation sample and judge evaluations for 24 responses. The judge is an auxiliary evaluator, not ground truth. Its small sample, rate-limit failure, and imperfect citation/factuality judgments must be considered when interpreting the results.

## Data and provenance

- **SciFact:** dataset accessed in the original notebook through the BEIR loader. See the [BEIR repository](https://github.com/beir-cellar/beir) and the [SciFact dataset paper](https://aclanthology.org/2020.emnlp-main.609/).
- **Bibliographic metadata:** supplied `s2_meta.json` contains Semantic Scholar URLs and available author/year/venue metadata.
- **Experiment artifacts:** copied from the provided backup archive without altering reported metric values.
- **Research source:** the provided notebook is retained as the reproduction source. Its Markdown section headings have been translated into English and cell outputs removed to keep the notebook portable.
- **Excluded file:** the supplied PDF report was intentionally not included, as requested. Personal names and group identifiers are not reproduced in the repository.

## Known limitations

1. The full SciFact corpus and model weights/indexes were not present in the supplied archive. The UI cannot show abstract text or execute arbitrary live retrieval without rebuilding/downloading those assets.
2. The exact original environment and model checkpoints are not bundled. Notebook reproduction may require dependency/version adjustments and GPU resources.
3. The RAG evaluation is based on a small sample; the LLM-as-a-judge is not a gold-standard evaluator.
4. Semantic Scholar metadata can be incomplete; missing fields remain blank.
5. Relevance qrels are incomplete by nature: an unjudged paper is not necessarily irrelevant or false.
6. NLI stance labels are model predictions and should not be treated as authoritative scientific conclusions.
7. Reported metrics are historical results from the supplied artifacts; this repository has not independently retrained models or recomputed the full test benchmark.

## Future work

- Package a versioned SciFact corpus snapshot with its dataset license and checksums.
- Export trained bi-encoder, cross-encoder, LambdaMART, confidence-model, and HNSW artifacts with reproducibility metadata.
- Add a live retrieval API with model loading, caching, and batched inference.
- Add abstract-text retrieval and verified citation rendering.
- Calibrate confidence on held-out data and report reliability diagrams / calibration metrics.
- Expand evaluation with expert assessment, citation entailment checks, and more robust statistical analysis.
- Add experiment tracking and a locked environment file.

## References

- Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims*. EMNLP. https://aclanthology.org/2020.emnlp-main.609/
- Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS Datasets and Benchmarks.
- Cormack, Clarke, and Buettcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR.
- Burges (2010). *From RankNet to LambdaRank to LambdaMART: An Overview*. Microsoft Research.
- Robertson and Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.

## License

No license file is included because the source archive did not specify a reuse license. Add a license only after confirming the rights for the code and included data/artifacts.
