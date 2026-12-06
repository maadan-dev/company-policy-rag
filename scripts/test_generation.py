
import json
import os

import numpy as np
from dotenv import load_dotenv
from groq import Groq

from app.ingestion import load_policy_sections
from app.retrieval import (
    embed_policy_sections,
    retrieve_multiple_queries,
)
from app.generation import generate_policy_answer


QUESTIONS = [
    "How many days of annual leave do I get after my probation ends?",
    "What percentage of my salary does the company contribute to my pension?",
]


def main():
    # Load environment variables
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    # Initialize Groq client once
    client = Groq(api_key=api_key)

    # Initialize embedding model once
    model = __import__("fastembed").TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

    # Load and embed policy documents once
    records = load_policy_sections("policies")
    enriched_records = embed_policy_sections(records, model)

    policy_embeddings = np.stack([
        record["embedding"]
        for record in enriched_records
    ])

    print(f"Loaded {len(enriched_records)} policy sections.")

    # Process questions
    for index, question in enumerate(QUESTIONS, start=1):
        print(f"\n{'=' * 75}")
        print(f"QUESTION {index}: {question}")
        print("=" * 75)

        # Retrieve relevant policy sections
        retrieved_sections = retrieve_multiple_queries(
            queries=[question],
            model=model,
            policy_embeddings=policy_embeddings,
            records=enriched_records,
            top_k_per_query=5,
        )

        # Generate answer
        result = generate_policy_answer(
            question=question,
            sections=retrieved_sections,
            client=client,
        )

        print("\nGENERATED RESPONSE:")
        print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
