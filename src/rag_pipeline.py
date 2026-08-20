from src.pdf_loader import load_pdf
from src.chunker import create_chunks
from src.embeddings import load_embedding_model, embed_documents, embed_query
from src.vector_store import create_index, search_index


def build_rag_pipeline():
    pages = load_pdf("data/WHO_CDS_IMAI_2004.1.pdf")
    chunks = create_chunks(pages)

    model = load_embedding_model()

    embeddings = embed_documents(
        model,
        [chunk["text"] for chunk in chunks]
    )

    index = create_index(embeddings)

    return model, chunks, index


def retrieve_context(model, chunks, index, question, k=5):
    query_embedding = embed_query(model, question)

    scores, indices = search_index(
        index,
        query_embedding,
        k=k
    )

    results = []

    for rank, idx in enumerate(indices[0], start=1):
        chunk = chunks[idx]

        results.append({
            "rank": rank,
            "score": float(scores[0][rank - 1]),
            "text": chunk["text"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "section": chunk["section"],
        })

    return results