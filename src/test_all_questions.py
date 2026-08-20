from src.rag_pipeline import build_rag_pipeline, retrieve_context
from src.generator import generate_answer
from src.evaluate_retrieval import load_evaluation


model, chunks, index = build_rag_pipeline()
evaluation_set = load_evaluation("data/evaluation.json")


for item in evaluation_set:
    question = item["question"]

    retrieved_chunks = retrieve_context(
        model,
        chunks,
        index,
        question,
        k=5
    )

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    print("\n" + "=" * 80)
    print("QUESTION:")
    print(question)

    print("\nANSWER:")
    print(answer)

    print("\nSOURCES:")
    for chunk in retrieved_chunks:
        print(
            f"Pages {chunk['page_start']}-{chunk['page_end']} "
            f"| {chunk['section']}"
        )