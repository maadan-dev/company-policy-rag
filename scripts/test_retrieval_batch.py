import numpy as np
from fastembed import TextEmbedding

from app.ingestion import load_policy_sections
from app.retrieval import (
    embed_policy_sections,
    retrieve_multiple_queries,
)
from app.generation import build_policy_context


QUESTIONS = [
    {
        "type": "HOTEL LIMIT",
        "question": "What is the maximum hotel cost per night for domestic business travel?",
    },
    {
        "type": "EXPENSE APPROVAL",
        "question": "What approval is required for an expense claim above NGN 50,000?",
    },
]


def main():
    # 1. Initialize the embedding model
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # 2. Load and embed policy sections once
    records = load_policy_sections("policies")
    enriched_records = embed_policy_sections(records, model)

    # 3. Build the policy embedding matrix once
    policy_embeddings = np.stack([
        record["embedding"] for record in enriched_records
    ])

    print(f"Loaded {len(enriched_records)} policy sections.")
    print(f"Embedding matrix shape: {policy_embeddings.shape}")

   # 4. Retrieve and combine results from multiple queries
    queries = [test["question"] for test in QUESTIONS]

    results = retrieve_multiple_queries(
        queries=queries,
        model=model,
        policy_embeddings=policy_embeddings,
        records=enriched_records,
        top_k_per_query=3,
    )
    
    context = build_policy_context(results)

    print("\n" + "=" * 75)
    print("CONTEXT THAT WILL BE SENT TO THE LLM")
    print("=" * 75)
    print(context)
    # 5. Display combined results
    print("\n" + "=" * 75)
    print("COMBINED RETRIEVAL RESULTS")
    print("=" * 75)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Document: {result['doc_id']}")
        print(f"Section: {result['section']} - {result['section_title']}")
        print(f"Best similarity: {result['similarity']:.4f}")
        print(f"Matched queries: {result['matched_queries']}")
        print(f"Content: {result['content']}")

    print("\n" + "=" * 75)
    print("ALL TESTS COMPLETED")

if __name__ == "__main__":
    main()