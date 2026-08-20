from sentence_transformers import SentenceTransformer


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
QUERY_PROMPT_NAME = "query"


def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def embed_documents(model, documents):
    return model.encode(documents)


def embed_query(model, query):
    return model.encode([query], prompt_name=QUERY_PROMPT_NAME)