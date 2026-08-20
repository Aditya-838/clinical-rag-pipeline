from src.rag_pipeline import build_rag_pipeline, retrieve_context
from src.generator import generate_answer


def check_grounding(answer, retrieved_chunks):
    context = " ".join(
        chunk["text"] for chunk in retrieved_chunks
    )

    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    if not answer_words:
        return False

    overlap = len(answer_words.intersection(context_words))
    overlap_ratio = overlap / len(answer_words)

    return overlap_ratio >= 0.30


def run_rag(question, k=5):
    model, chunks, index = build_rag_pipeline()

    retrieved_chunks = retrieve_context(
        model,
        chunks,
        index,
        question,
        k=k
    )

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    grounded = check_grounding(
        answer,
        retrieved_chunks
    )

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks,
        "grounded": grounded
    }