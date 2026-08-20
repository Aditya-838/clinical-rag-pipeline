import json
import os

from src.rag_pipeline import build_rag_pipeline, retrieve_context
from src.generator import generate_answer


RESULTS_PATH = "data/generation_results.json"


def load_evaluation(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_existing_results():
    if not os.path.exists(RESULTS_PATH):
        return []

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_results(results):
    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False
        )


def evaluate_generation():
    model, chunks, index = build_rag_pipeline()

    evaluation_set = load_evaluation(
        "data/generation_evaluation.json"
    )

    results = load_existing_results()

    completed_questions = {
        item["question"]
        for item in results
    }

    for item in evaluation_set:

        question = item["question"]

        if question in completed_questions:
            print(f"\nSkipping already completed: {question}")
            continue

        print("\n" + "=" * 80)
        print("QUESTION:")
        print(question)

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

        result = {
            "question": question,
            "answer": answer,
            "expected_pages": item["expected_pages"],
            "retrieved_pages": [
                {
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "section": chunk["section"]
                }
                for chunk in retrieved_chunks
            ]
        }

        results.append(result)

        # Save immediately after each successful API call.
        save_results(results)

        print("\nANSWER:")
        print(answer)

        print("\nEXPECTED PAGES:")
        print(item["expected_pages"])

        print("\nRETRIEVED SOURCES:")
        for chunk in retrieved_chunks:
            print(
                f"Pages {chunk['page_start']}-{chunk['page_end']} "
                f"| Section: {chunk['section']}"
            )

        print(
            f"\nSaved progress: "
            f"{len(results)}/{len(evaluation_set)} questions"
        )

    print("\n" + "=" * 80)
    print("Generation evaluation progress saved.")
    print(
        f"Completed: {len(results)}/{len(evaluation_set)}"
    )


if __name__ == "__main__":
    evaluate_generation()