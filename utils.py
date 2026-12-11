import os
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types

MODEL = "gemini-2.5-flash"  # change if Google renames/retires it


def load_pdf(path: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks (by characters)."""
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_index(chunks: list[str]):
    """Build a TF-IDF index over the chunks."""
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    return vectorizer, matrix


def retrieve(query: str, chunks: list[str], vectorizer, matrix, k: int = 4) -> list[str]:
    """Return the top-k chunks most similar to the query."""
    scores = cosine_similarity(vectorizer.transform([query]), matrix).flatten()
    top_idx = scores.argsort()[::-1][:k]
    return [chunks[i] for i in top_idx if scores[i] > 0]


def ask_gemini(question: str, context_chunks: list[str], history: list[tuple[str, str]]) -> str:
    """Answer the question using only the retrieved PDF context."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    context = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no relevant text found)"
    system = (
        "You answer questions strictly based on the provided PDF excerpts. "
        "If the answer is not in the excerpts, say you couldn't find it in the document. "
        "Be clear and concise.\n\n"
        f"PDF excerpts:\n{context}"
    )

    # Last few turns as plain text so follow-up questions work
    convo = ""
    for user_msg, ai_msg in history[-4:]:
        convo += f"User: {user_msg}\nAI: {ai_msg}\n"
    convo += f"User: {question}\nAI:"

    response = client.models.generate_content(
        model=MODEL,
        contents=convo,
        config=types.GenerateContentConfig(system_instruction=system),
    )
    return response.text