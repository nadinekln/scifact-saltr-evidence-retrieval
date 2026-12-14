# Data and experiment artifacts

`experiments/` contains the archived outputs supplied with the project: held-out runs, train-CV and test metrics, RAG generations and judge results, candidate splits, and HNSW statistics.

`metadata/s2_meta.json` maps document IDs to available bibliographic metadata.

The original SciFact corpus and abstract text are not included in the upload. The reproduction notebook downloads SciFact through BEIR. No model checkpoints or ANN index files were supplied.
