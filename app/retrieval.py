from typing import Any
from fastembed import TextEmbedding
import numpy as np

def embed_policy_sections(
    records: list[dict[str, Any]],
    model: TextEmbedding,
) -> list[dict[str, Any]]:
    """
    Generate embeddings for each policy section record using `model.passage_embed()`
    over the document title, section title, and section content, and attach each
    embedding back to its record while retaining all metadata.
    """
    texts = [
        "\n".join(
            part
            for part in (
                record.get("doc_title", record["doc_id"]),
                record.get("section_title", ""),
                record["content"],
            )
            if part
        )
        for record in records
    ]
    embeddings = list(model.passage_embed(texts))

    enriched_records: list[dict[str, Any]] = []
    for record, embedding in zip(records, embeddings, strict=True):
        enriched_records.append(
            {
                **record,
                "embedding": np.asarray(embedding),
            }
        )

    return enriched_records

def calculate_similarities(
    question_embedding: np.ndarray,
    policy_embeddings: np.ndarray,
) -> np.ndarray:
    """
    Calculate cosine similarity between one question embedding
    and every policy embedding.
    """

    dot_products = policy_embeddings @ question_embedding

    policy_norms = np.linalg.norm(policy_embeddings, axis=1)
    question_norm = np.linalg.norm(question_embedding)

    similarities = dot_products / (policy_norms * question_norm)

    return similarities


def rank_policy_sections(
    similarities: np.ndarray,
    records: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:

    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in ranked_indices:
        result = {
            **records[index],
            "similarity": float(similarities[index]),
        }
        results.append(result)

    return results

def retrieve_multiple_queries(
    queries: list[str],
    model: TextEmbedding,
    policy_embeddings: np.ndarray,
    records: list[dict[str, Any]],
    top_k_per_query: int = 3,
) -> list[dict[str, Any]]:
    """
    Retrieve and combine policy sections matching multiple queries.
    Duplicate sections are merged while preserving their query matches.
    """

    if not queries:
        raise ValueError("At least one query is required.")

    combined_results = {}

    for query in queries:
        query = query.strip()

        if not query:
            raise ValueError("Queries cannot be empty.")

        # Embed this query
        question_embedding = np.asarray(
            list(model.query_embed(query))[0]
        )

        # Calculate similarities against all policy sections
        similarities = calculate_similarities(
            question_embedding,
            policy_embeddings,
        )

        # Retrieve the top matches for this query
        results = rank_policy_sections(
            similarities,
            records,
            top_k=top_k_per_query,
        )

        # Combine results and remove duplicate sections
        for result in results:
            key = (result["doc_id"], result["section"])

            if key not in combined_results:
                combined_results[key] = {
                    **result,
                    "matched_queries": [query],
                    "query_scores": [
                        {
                            "query": query,
                            "similarity": result["similarity"],
                        }
                    ],
                }
            else:
                existing = combined_results[key]

                existing["matched_queries"].append(query)
                existing["query_scores"].append({
                    "query": query,
                    "similarity": result["similarity"],
                })

                existing["similarity"] = max(
                    existing["similarity"],
                    result["similarity"],
                )

    # Sort all unique sections by their best similarity score
    return sorted(
        combined_results.values(),
        key=lambda item: item["similarity"],
        reverse=True,
    )