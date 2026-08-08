# Reflection Note

With more data or time:
1. **Embeddings & LLMs**: Upgrade from TF-IDF n-grams to fine-tuned sentence transformers (e.g. SetFit / DeBERTa) for better semantic context.
2. **Multi-Label Triage**: Support multi-label classification for tickets overlapping categories and predict sub-tags (e.g., Refund Request).
3. **Active Learning**: Log tickets routed to manual review (<60% confidence) and use human corrections for continuous model retraining.
