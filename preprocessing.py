from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from tkinter import Tk, filedialog


# Select PDF
def select_pdf():
    root = Tk()
    root.withdraw()

    pdf_path = filedialog.askopenfilename(
        title="Select a PDF document",
        filetypes=[("PDF Files", "*.pdf")]
    )

    root.destroy()
    return pdf_path


# Extract text from PDF
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    return text


# Divide text into chunks
def chunk_text(text, chunk_size=200, overlap=40):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):

        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

        if i + chunk_size >= len(words):
            break

    return chunks


# Main program


pdf_path = select_pdf()

if not pdf_path:
    print("No file selected.")
    exit()

text = extract_text(pdf_path)
chunks = chunk_text(text)

print("Selected file:", pdf_path)
print("Total words:", len(text.split()))
print("Total chunks:", len(chunks))

    # Display first three chunks
for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\n--- Chunk {i} ---")
    print("Words:", len(chunk.split()))
    print(chunk)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings for all chunks
embeddings = model.encode(
    chunks,
    normalize_embeddings=True,
    show_progress_bar=True
)

# Display embedding information
print("\nTotal embeddings:", len(embeddings))
print("Embedding shape:", embeddings.shape)
print("First embedding (first 10 values):")
print(embeddings[0][:10])

