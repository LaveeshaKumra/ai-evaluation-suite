"""Generate a grounded answer from retrieved context."""
import ollama

from src.config import settings

_client = ollama.Client(host=settings.ollama_base_url)

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. "
    "Answer the user's question using ONLY the context provided below. "
    "Do not use prior knowledge. "
    "If the answer is not contained in the context, reply exactly: "
    "\"I don't know based on the provided information.\" "
    "Keep answers concise."
)


def generate_answer(question: str, context_chunks: list[str]) -> str:
    context_block = "\n\n".join(f"- {c}" for c in context_chunks)
    user_message = f"Context:\n{context_block}\n\nQuestion: {question}"

    response = _client.chat(
        model=settings.generation_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        options={"temperature": 0.0},
    )
    return response["message"]["content"].strip()
