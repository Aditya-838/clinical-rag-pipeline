import json

from src.pdf_loader import load_pdf
from src.chunker import create_chunks
from src.embeddings import load_embedding_model, embed_documents, embed_query
from src.vector_store import create_index, search_index


def load_evaluation(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_matches_expected_pages(chunk, expected_pages):
    chunk_pages = set(
        range(
            chunk["page_start"],
            chunk["page_end"] + 1
        )
    )

    return bool(chunk_pages.intersection(expected_pages))


def evaluate_retrieval():
    pages = load_pdf("data/WHO_CDS_IMAI_2004.1.pdf")
    chunks = create_chunks(pages)

    model = load_embedding_model()

    embeddings = embed_documents(
        model,
        [chunk["text"] for chunk in chunks]
    )

    index = create_index(embeddings)

    evaluation_set = load_evaluation("data/evaluation.json")

    successful_questions = 0
    rank_1_correct = 0

    for item in evaluation_set:
        query_embedding = embed_query(
            model,
            item["question"]
        )

        scores, indices = search_index(
            index,
            query_embedding,
            k=5
        )

        expected_pages = set(item["expected_pages"])

        found = False

        print("\nQuestion:", item["question"])

        for rank, idx in enumerate(indices[0], start=1):
            chunk = chunks[idx]

            match = chunk_matches_expected_pages(
                chunk,
                expected_pages
            )

            if match:
                found = True

            print(
                f"Rank {rank}: "
                f"pages {chunk['page_start']}-{chunk['page_end']} | "
                f"section: {chunk['section']} | "
                f"score: {float(scores[0][rank - 1]):.4f} | "
                f"match: {match}"
            )

            print(
                chunk["text"][:300].replace("\n", " ")
            )

        if found:
            successful_questions += 1

        first_chunk = chunks[indices[0][0]]

        if chunk_matches_expected_pages(
            first_chunk,
            expected_pages
        ):
            rank_1_correct += 1

    total = len(evaluation_set)

    print("\n===== RETRIEVAL BASELINE =====")

    print(
        f"Correct expected-page retrieval: "
        f"{successful_questions}/{total}"
    )

    print(
        f"Correct Rank-1 retrieval: "
        f"{rank_1_correct}/{total}"
    )


if __name__ == "__main__":
    evaluate_retrieval()