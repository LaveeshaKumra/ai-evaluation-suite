"""Run the RAG end-to-end on a few questions (plumbing check, not evaluation)."""
from src.rag_pipeline import RAGPipeline

QUESTIONS = [
    "How much does the Pro plan cost per month?",
    "Which platforms is Nimbus Notes available on?",
    "Who is the CEO of Nimbus Notes?",
]


def main():
    pipeline = RAGPipeline.from_knowledge_base()
    for q in QUESTIONS:
        result = pipeline.ask(q)
        print(f"Q: {result.question}")
        print(f"A: {result.answer}")
        print(f"   sources: {result.sources}\n")


if __name__ == "__main__":
    main()
