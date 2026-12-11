from utils import load_pdf, chunk_text, build_index, retrieve, ask_gemini

PDF_PATH = "pdf/python.pdf"


def main():
    text = load_pdf(PDF_PATH)
    chunks = chunk_text(text)
    vectorizer, matrix = build_index(chunks)
    history = []
    print(chunks)
    print("THIS IS THE VECTORIZERS")
    print(vectorizer)
    print("Chatbot ready. Type 'exit' to quit.\n")
    while True:
        question = input("User: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        context = retrieve(question, chunks, vectorizer, matrix)
        print("THIS IS CONTEXT PASSES THE GEMINN")
        print(context)
        answer = ask_gemini(question, context, history)
        print(f"AI: {answer}\n")
        history.append((question, answer))


if __name__ == "__main__":
    main()