import logging
import os

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from groq import Groq
from fastembed import TextEmbedding

from app.ingestion import load_policy_sections
from app.retrieval import (
    embed_policy_sections,
    retrieve_multiple_queries,
)
from app.generation import generate_policy_answer
from app.schemas import (
    AskRequest,
    AskResponse,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = PROJECT_ROOT / "policies"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load environment variables
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    model = TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

    records = load_policy_sections(POLICY_DIR)
    enriched_records = embed_policy_sections(records, model)

    policy_embeddings = np.stack([
        record["embedding"]
        for record in enriched_records
    ])

    client = Groq(api_key=api_key)

    # Store reusable resources on the application
    app.state.embedding_model = model
    app.state.policy_records = enriched_records
    app.state.policy_embeddings = policy_embeddings
    app.state.groq_client = client

    logger.info(
        "Application initialized with %s policy sections.",
        len(enriched_records),
    )

    try:
        yield
    finally:
        client.close()


app = FastAPI(
    title="Kestrel Nova Company Policy Assistant",
    description="A policy-grounded Q&A assistant with citations.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request):
    question = payload.question

    if not question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    try:
        # Retrieve relevant policy sections
        sections = retrieve_multiple_queries(
            queries=[question],
            model=request.app.state.embedding_model,
            policy_embeddings=request.app.state.policy_embeddings,
            records=request.app.state.policy_records,
            top_k_per_query=5,
        )

        # Generate a grounded answer
        result = generate_policy_answer(
            question=question,
            sections=sections,
            client=request.app.state.groq_client,
        )

        return AskResponse.model_validate(result)

    except Exception as exc:
        logger.exception(
            "Failed to process policy question."
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your question.",
        ) from exc
