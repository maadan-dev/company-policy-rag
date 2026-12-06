import numpy as np
from fastembed import TextEmbedding

from app.ingestion import load_policy_sections
from app.retrieval import (
    embed_policy_sections,
    calculate_similarities,
    rank_policy_sections,
)


def main():
    # Load the embedding model
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # Load and embed policy documents
    records = load_policy_sections("policies")
    enriched_records = embed_policy_sections(records, model)

    # Stack all policy embeddings into a matrix
    policy_embeddings = np.stack([
        record["embedding"] for record in enriched_records
    ])

    # Our first test question
    question = "What percentage of my salary does the company contribute to my pension?"

    # Generate the question embedding
    question_embedding = np.asarray(
        list(model.query_embed(question))[0]
    )

    # Calculate similarity against all policy sections
    similarities = calculate_similarities(
        question_embedding,
        policy_embeddings,
    )

    # Retrieve the top three matches
    results = rank_policy_sections(
        similarities,
        enriched_records,
        top_k=3,
    )

    # Display results
    for result in results:
        print(f"\nDocument: {result['doc_id']}")
        print(f"Section: {result['section']} - {result['section_title']}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Content: {result['content']}")


if __name__ == "__main__":
    main()