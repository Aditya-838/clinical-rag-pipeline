from src.rag_pipeline import build_rag_pipeline, retrieve_context
from src.generator import generate_answer


question = "What are the steps to assess acute illness?"

model, chunks, index = build_rag_pipeline()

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

print("\nQuestion:")
print(question)

print("\nAnswer:")
print(answer)

print("\nSources:")
for chunk in retrieved_chunks:
    print(
        f"Pages {chunk['page_start']}-{chunk['page_end']} "
        f"| Section: {chunk['section']}"
    )