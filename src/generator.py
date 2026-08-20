import os

from dotenv import load_dotenv
from google import genai


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(
        [
            f"[Pages {chunk['page_start']}-{chunk['page_end']}]\n"
            f"{chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
You are answering questions using the provided WHO clinical document.

Answer the question using only the provided context.

Do not use outside medical knowledge.

If the context does not contain enough information to answer the question, say:
"Insufficient information in the provided document."

Question:
{question}

Context:
{context}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    return response.text