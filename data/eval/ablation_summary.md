# Agentic RAG Ablation Study

| Pipeline | Keyword_Hit@5 | MRR@5 | Answer_Accuracy | Faithfulness | Avg_Latency_s |
|---|---:|---:|---:|---:|---:|
| V1_Naive_Dense | 62.5% | 0.589 | 45.0% | 95.0% | 4.12s |
| V2_Hybrid_Rerank | 93.8% | 0.844 | 80.0% | 95.0% | 9.61s |
| V3_Agentic_RAG | 87.5% | 0.781 | 80.0% | 100.0% | 15.16s |
