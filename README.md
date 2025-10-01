# Machine Learning PDF Vector Search

This project provides a simple pipeline to extract text from PDF files, split the text into manageable chunks, embed the chunks using a transformer model, and build a FAISS vector index for efficient semantic search.

## Features

- Extracts text from PDF files using PyMuPDF.
- Splits text into overlapping chunks for better context retention.
- Embeds text chunks using Sentence Transformers.
- Builds a FAISS vector index for fast similarity search.
- Supports querying the index to retrieve the most relevant text chunks.

## Project Structure

```
.
├── codes/
│   ├── __init__.py
│   └── sample.py         # Main logic for PDF vector store
├── data/
│   └── train_data.pdf    # Example PDF file(s)
├── main.py               # Entry point (prints hello message)
├── requirements.txt      # Python dependencies
├── pyproject.toml        # Project metadata and dependencies
├── .python-version       # Python version (3.12)
└── README.md             # Project documentation
```

## Installation

1. **Clone the repository:**
   ```sh
   git clone <your-repo-url>
   cd Machine_learning
   ```

2. **Set up a Python 3.12 environment** (recommended):
   ```sh
   python3.12 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```

## Usage

1. **Add your PDF files** to the `data/` directory.

2. **Run the vector store script:**
   ```sh
   python codes/sample.py
   ```

   This will:
   - Load all PDFs from the data folder
   - Extract and chunk the text
   - Build a FAISS index
   - Run a sample query and print the top results

3. **Modify the query** in sample.py as needed:
   ```python
   query = "your search question here"
   results = pdf_store.query(query, k=3)
   ```

## Example Output

```
✅ Indexed 12 chunks

--- Top Results ---
1. <Preview of most relevant chunk>...

2. <Preview of next relevant chunk>...

3. <Preview of third relevant chunk>...
```

## Dependencies

- numpy
- faiss-cpu
- PyMuPDF
- sentence-transformers
- langchain

All dependencies are listed in requirements.txt.

## Notes

- Make sure your PDFs are not encrypted or password-protected.
- For large PDF collections, indexing may take some time and require sufficient memory.

## License

MIT License (add your license here if different)
```

