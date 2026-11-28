import faiss
import numpy as np
import ollama

from preprocessing import chunks, model, embeddings

# Convert embeddings to float32
embeddings = np.asarray(embeddings, dtype="float32")

# Get embedding dimensions
dimension = embeddings.shape[1]

# Create FAISS index
index = faiss.IndexFlatIP(dimension)

# Add embeddings to the index
index.add(embeddings)

print("Total indexed chunks:", index.ntotal)

def retrieve(question, k=3):

    # Generate question embedding
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    # Search for similar chunks
    scores, indices = index.search(
        query_embedding,
        min(k, len(chunks))
    )

    retrieved_chunks = [
        chunks[i] for i in indices[0]
    ]

    return retrieved_chunks

def generate_answer(question, retrieved_chunks):

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
    Answer the question using only the provided context.
    If the answer is not available in the context,
    say that the information was not found.

    Context:
    {context}

    Question:
    {question}
    """

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0}
    )

    return response["message"]["content"]

if __name__ == "__main__":

    while True:

        question = input("\nEnter your question (or exit): ")

        if question.lower() == "exit":
            break

        retrieved_chunks = retrieve(question)

        print("\n--- Retrieved Chunks ---")

        for i, chunk in enumerate(retrieved_chunks, start=1):
            print(f"\nChunk {i}:")
            print(chunk)

        answer = generate_answer(question, retrieved_chunks)

        print("\n--- Generated Answer ---")
        print(answer)