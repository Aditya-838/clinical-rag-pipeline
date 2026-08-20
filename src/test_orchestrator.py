from src.orchestrator import run_rag


question = "What are the steps to assess acute illness?"

result = run_rag(question)

print("\nQuestion:")
print(result["question"])

print("\nAnswer:")
print(result["answer"])

print("\nGrounded:")
print(result["grounded"])

print("\nSources:")
for chunk in result["sources"]:
    print(
        f"Pages {chunk['page_start']}-{chunk['page_end']} "
        f"| Section: {chunk['section']}"
    )