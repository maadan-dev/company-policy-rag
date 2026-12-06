import csv
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from app.ingestion import load_policy_sections
from app.retrieval import (
    embed_policy_sections,
    calculate_similarities,
    rank_policy_sections,
)


THRESHOLD = 0.73
QUESTION_FILE = Path("test_questions.csv")
OUTPUT_FILE = Path("retrieval_evaluation.csv")

UNANSWERABLE_IDS = {13, 14, 15}


def load_questions(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        question_column = next(
            (
                column for column in reader.fieldnames or []
                if "question" in column.lower()
            ),
            None,
        )

        if question_column is None:
            raise ValueError(
                f"No question column found. Available columns: {reader.fieldnames}"
            )

        id_column = next(
            (
                column for column in reader.fieldnames or []
                if column.lower().strip() in {"id", "question_id"}
            ),
            None,
        )

        questions = []

        for index, row in enumerate(reader, start=1):
            question = (row.get(question_column) or "").strip()

            if not question:
                raise ValueError(f"Question {index} is empty.")

            questions.append({
                "id": row.get(id_column, str(index)) if id_column else str(index),
                "question_number": index,
                "question": question,
                "expected_answerable": index not in UNANSWERABLE_IDS,
            })

    if len(questions) != 15:
        raise ValueError(
            f"Expected 15 questions, but found {len(questions)}."
        )

    return questions


def main():
    # Load questions
    questions = load_questions(QUESTION_FILE)

    # Initialize embedding model
    model = TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

    # Load and embed policies once
    records = load_policy_sections("policies")
    enriched_records = embed_policy_sections(records, model)

    policy_embeddings = np.stack([
        record["embedding"]
        for record in enriched_records
    ])

    print(f"Policy sections: {len(enriched_records)}")
    print(f"Embedding matrix: {policy_embeddings.shape}")
    print(f"Questions: {len(questions)}")
    print(f"Provisional threshold: {THRESHOLD}")

    # Evaluation counters
    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0

    output_rows = []

    # Evaluate each question
    for test in questions:
        question = test["question"]

        question_embedding = np.asarray(
            list(model.query_embed(question))[0]
        )

        similarities = calculate_similarities(
            question_embedding,
            policy_embeddings,
        )

        results = rank_policy_sections(
            similarities,
            enriched_records,
            top_k=5,
        )

        top_score = results[0]["similarity"]
        predicted_answerable = top_score >= THRESHOLD
        expected_answerable = test["expected_answerable"]

        # Compare prediction against expected outcome
        if expected_answerable and predicted_answerable:
            outcome = "TRUE POSITIVE"
            true_positive += 1

        elif not expected_answerable and predicted_answerable:
            outcome = "FALSE POSITIVE"
            false_positive += 1

        elif not expected_answerable and not predicted_answerable:
            outcome = "TRUE NEGATIVE"
            true_negative += 1

        else:
            outcome = "FALSE NEGATIVE"
            false_negative += 1

        print(f"\n{'=' * 75}")
        print(f"Question {test['id']}: {question}")
        print(f"Expected answerable: {expected_answerable}")
        print(f"Top similarity: {top_score:.4f}")
        print(f"Predicted answerable: {predicted_answerable}")
        print(f"Evaluation: {outcome}")

        row = {
            "id": test["id"],
            "question": question,
            "expected_answerable": expected_answerable,
            "top_similarity": round(float(top_score), 4),
            "predicted_answerable": predicted_answerable,
            "outcome": outcome,
        }

        for rank, result in enumerate(results, start=1):
            print(
                f"  Rank {rank}: "
                f"{result['doc_id']} "
                f"Section {result['section']} "
                f"({result['similarity']:.4f})"
            )

            row[f"rank_{rank}_doc"] = result["doc_id"]
            row[f"rank_{rank}_section"] = result["section"]
            row[f"rank_{rank}_score"] = round(
                float(result["similarity"]), 4
            )

        output_rows.append(row)

    # Export evaluation results
    fieldnames = list(output_rows[0].keys())

    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    # Print summary
    print(f"\n{'=' * 75}")
    print("EVALUATION SUMMARY")
    print(f"{'=' * 75}")
    print(f"True positives:  {true_positive}")
    print(f"False positives: {false_positive}")
    print(f"True negatives:  {true_negative}")
    print(f"False negatives: {false_negative}")

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()