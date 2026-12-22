
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from io import BytesIO
from docx import Document
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
import json


# Project folder paths
BASE_DIR = Path(__file__).resolve().parent.parent

REGISTRY_FILE = BASE_DIR / "documents.json"
CHROMA_DIR = BASE_DIR / "chroma_db"


# Create FastAPI application
app = FastAPI(title="Multi Capability Assistant")


# Load embedding model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = chroma_client.get_or_create_collection(
    name="uploaded_documents"
)


# Read document details
def load_documents():

    with open(REGISTRY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# Save document details
def save_documents(documents):

    with open(REGISTRY_FILE, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=4)


# Extract text from PDF
def extract_pdf_text(file_bytes):

    pdf = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    text = ""

    for page in pdf:
        text += page.get_text() + "\n"

    pdf.close()

    return text


# Extract text from Word document
def extract_word_text(file_bytes):

    word_file = Document(BytesIO(file_bytes))

    text = ""

    for paragraph in word_file.paragraphs:
        text += paragraph.text + "\n"

    return text


# Split text into smaller chunks
def create_chunks(text, chunk_size=512, overlap=50):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Generate document ID
def generate_document_id(documents):

    number = len(documents) + 1

    return f"d{number}"


# Upload document API
@app.post("/documents", status_code=201)
def upload_document(file: UploadFile = File(...)):

    filename = file.filename or ""

    extension = Path(filename).suffix.lower()

    # Accept only PDF and DOCX files
    if extension not in [".pdf", ".docx"]:
        raise HTTPException(
            status_code=415,
            detail="Only PDF and DOCX files are supported"
        )

    # Read uploaded file
    file_bytes = file.file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    # Extract document text
    try:

        if extension == ".pdf":
            text = extract_pdf_text(file_bytes)

        else:
            text = extract_word_text(file_bytes)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded document"
        )

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable text found in the document"
        )

    # Create text chunks
    chunks = create_chunks(text)

    # Generate embeddings
    embeddings = embedding_model.encode(chunks).tolist()

    # Read existing documents
    documents = load_documents()

    # Generate document ID
    document_id = generate_document_id(documents)

    # Create unique IDs for chunks
    chunk_ids = [
        f"{document_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    # Add metadata to each chunk
    metadatas = [
        {
            "document_id": document_id,
            "file_name": filename
        }
        for _ in chunks
    ]

    # Store chunks in ChromaDB
    collection.add(
        ids=chunk_ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # Save document information
    documents.append({
        "id": document_id,
        "name": filename
    })

    save_documents(documents)

    # Return upload result
    return {
        "id": document_id,
        "chunks": len(chunks)
    }


# List uploaded documents API
@app.get("/documents")
def list_documents():

    documents = load_documents()

    return documents
