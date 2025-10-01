import os
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss
import numpy as np


class PDFVectorStore:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", chunk_size=1000, chunk_overlap=100):
        # Embedding model
        self.model = SentenceTransformer(model_name)

        # Text splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap
        )

        # Store text chunks
        self.chunks = []

        # Initialize FAISS index (empty for now)
        self.index = None

    # 1. Extract text from a single PDF
    def extract_text_from_pdf(self, pdf_path):
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text("text")
        return text

    # 2. Load PDFs from a folder
    def load_pdfs(self, folder_path):
        all_texts = []
        for file in os.listdir(folder_path):
            if file.endswith(".pdf"):
                text = self.extract_text_from_pdf(os.path.join(folder_path, file))
                all_texts.append(text)
        return all_texts

    # 3. Chunk text and store internally
    def create_chunks(self, texts):
        self.chunks = []
        for text in texts:
            self.chunks.extend(self.splitter.split_text(text))
        return self.chunks

    # 4. Build FAISS index
    def build_index(self):
        embeddings = self.model.encode(self.chunks, convert_to_numpy=True)
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(embeddings)
        print(f"✅ Indexed {len(self.chunks)} chunks")

    # 5. Query the index
    def query(self, query_text, k=5):
        if self.index is None:
            raise ValueError("Index not built yet. Call build_index() first.")
        q_emb = self.model.encode([query_text])
        D, I = self.index.search(np.array(q_emb).astype("float32"), k)
        print(D)
        results = [self.chunks[i] for i in I[0]]
        return results


# ------------------- Example Usage -------------------
if __name__ == "__main__":
    pdf_store = PDFVectorStore()

    # Load PDFs
    texts = pdf_store.load_pdfs("../data")

    # Chunk texts
    pdf_store.create_chunks(texts)

    # Build FAISS index
    pdf_store.build_index()

    # Run query
    query = "what is Scaled Dot-Product Attention"
    results = pdf_store.query(query, k=3)

    print("\n--- Top Results ---")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r[:200]}...\n")  # show preview
