from fastembed import TextEmbedding
import numpy as np

sentences = [
    "Employees receive 20 working days of annual leave.",
    "How many days off can I take every year?",
    "Company laptops must be returned when employment ends.",
]

model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

embeddings = list(model.embed(sentences))

print(f"Number of embeddings: {len(embeddings)}")

for idx, vector in enumerate(embeddings, start=1):
    print(f"\nSentence {idx}:")
    print(f"  Dimensions: {len(vector)}")
    print(f"  First 5 values: {vector[:5]}")

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return float(dot_product / (norm_a * norm_b))


sim_1_2 = cosine_similarity(embeddings[0], embeddings[1])
sim_1_3 = cosine_similarity(embeddings[0], embeddings[2])

print(f"Cosine similarity (Sentence 1 vs Sentence 2): {sim_1_2:.4f}")
print(f"Cosine similarity (Sentence 1 vs Sentence 3): {sim_1_3:.4f}")