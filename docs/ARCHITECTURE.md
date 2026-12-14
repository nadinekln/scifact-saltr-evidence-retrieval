# Architecture

```mermaid
flowchart TD
    A[Scientific claim] --> B[Candidate retrieval]
    B --> C[BM25]
    B --> D[Dense bi-encoders]
    C --> E[Hybrid fusion / RRF]
    D --> E
    E --> F[Top-50 candidate pool]
    F --> G[Cross-encoder reranking]
    F --> H[NLI stance signals]
    G --> I[SALTR LambdaMART]
    H --> I
    I --> J[Confidence policy]
    J -->|Sufficient evidence| K[Cited RAG answer]
    J -->|Weak evidence| L[Qualified answer or abstention]
    M[Archived benchmark artifacts] --> N[Streamlit results explorer]
    I --> N
    K --> N
    L --> N
```

The shipped Streamlit app currently consumes the archived experiment artifacts. The notebook is the source for rebuilding the retrieval and model pipeline when the dataset and compute environment are available.
