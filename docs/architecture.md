# Architecture

```mermaid
flowchart TD
    A[Transaction] --> B[FastAPI validation]
    B --> C[ML risk model]
    B --> D[AML rules engine]
    C --> E[Combined risk score]
    D --> E
    E --> F[Policy retrieval]
    E --> G[Transaction graph]
    F --> H[Investigation summary]
    G --> H
    H --> I{Human analyst}
    I --> J[Escalate]
    I --> K[Close false positive]
    I --> L[Request information]
    J --> M[Immutable-style case history]
    K --> M
    L --> M
```

## Design decisions

- **Hybrid detection:** supervised probability and explicit rules are kept separate before combination, so analysts can see both sources.
- **Human control:** no endpoint autonomously blocks an account or alleges wrongdoing.
- **Reproducibility:** generated data uses a fixed seed and named injected scenarios.
- **Evaluation:** model selection uses PR-AUC because suspicious cases are intentionally rare.
- **Explainability:** the base build exposes global feature importance. Local SHAP values are a documented extension.
- **Policy grounding:** an offline TF-IDF retriever provides cited policy sections without requiring a paid LLM key.
- **Operational evidence:** runtime request, error and latency metrics are exposed from the service.

