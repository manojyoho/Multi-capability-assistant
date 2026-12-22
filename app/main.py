import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import json
from pathlib import Path
from io import BytesIO

import fitz
import chromadb
import ollama

from docx import Document
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_FILE = BASE_DIR / "documents.json"
CHROMA_PATH = BASE_DIR / "chroma_db"


# --------------------------------------------------
# 2. CREATE FASTAPI APP
# --------------------------------------------------

app = FastAPI(title="Multi Capability Assistant")


# --------------------------------------------------
# 3. PYDANTIC MODELS
# --------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


class Source(BaseModel):
    file: str
    page: int | None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


# --------------------------------------------------
# 4. LOAD EMBEDDING MODEL
# --------------------------------------------------

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# 5. CONNECT TO CHROMADB
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name="uploaded_documents_v2",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 6. CHAT MEMORY
# --------------------------------------------------

chat_memory = {}


# --------------------------------------------------
# 7. LOAD DOCUMENT DETAILS
# --------------------------------------------------

def load_documents():

    if DOCUMENTS_FILE.exists():

        with open(DOCUMENTS_FILE, "r") as file:
            return json.load(file)

    return []


# --------------------------------------------------
# 8. SAVE DOCUMENT DETAILS
# --------------------------------------------------

def save_documents(documents):

    with open(DOCUMENTS_FILE, "w") as file:
        json.dump(documents, file, indent=4)


# --------------------------------------------------
# 9. EXTRACT PDF TEXT WITH PAGE NUMBERS
# --------------------------------------------------

def extract_pdf_text(file_bytes):

    pdf = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text()

        pages.append({
            "page": page_number,
            "text": text
        })

    pdf.close()

    return pages


# --------------------------------------------------
# 10. EXTRACT WORD DOCUMENT TEXT
# --------------------------------------------------

def extract_docx_text(file_bytes):

    document = Document(BytesIO(file_bytes))

    text = ""

    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"

    return text


# --------------------------------------------------
# 11. CREATE TEXT CHUNKS
# --------------------------------------------------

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


# --------------------------------------------------
# 12. CREATE PDF CHUNKS WITH PAGE NUMBERS
# --------------------------------------------------

def create_pdf_chunks(pages):

    chunks = []

    for page in pages:

        page_number = page["page"]

        page_text = page["text"]

        page_chunks = create_chunks(page_text)

        for chunk in page_chunks:

            chunks.append({
                "text": chunk,
                "page": page_number
            })

    return chunks


# --------------------------------------------------
# 13. GENERATE DOCUMENT ID
# --------------------------------------------------

def generate_document_id():

    documents = load_documents()

    document_id = f"d{len(documents) + 1}"

    return document_id


# --------------------------------------------------
# 14. UPLOAD DOCUMENT API
# --------------------------------------------------

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):

    filename = file.filename

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="File name is missing"
        )

    file_extension = Path(filename).suffix.lower()

    if file_extension not in [".pdf", ".docx"]:

        raise HTTPException(
            status_code=415,
            detail="Only PDF and DOCX files are supported"
        )

    file_bytes = await file.read()

    # Extract text and create chunks
    if file_extension == ".pdf":

        pages = extract_pdf_text(file_bytes)

        chunks = create_pdf_chunks(pages)

    else:

        text = extract_docx_text(file_bytes)

        docx_chunks = create_chunks(text)

        chunks = [
            {
                "text": chunk,
                "page": None
            }
            for chunk in docx_chunks
        ]

    if not chunks:

        raise HTTPException(
            status_code=400,
            detail="No text found in the uploaded document"
        )

    document_id = generate_document_id()

    # Get chunk text
    chunk_texts = [
        chunk["text"] for chunk in chunks
    ]

    # Create embeddings
    embeddings = embedding_model.encode(
        chunk_texts
    ).tolist()

    # Create metadata
    metadatas = []

    for chunk in chunks:

        page_number = chunk["page"]

        if page_number is None:
            page_number = -1

        metadatas.append({
            "document_id": document_id,
            "file_name": filename,
            "page": page_number
        })

    # Create unique chunk IDs
    chunk_ids = [
        f"{document_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    # Store chunks in ChromaDB
    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # Save document information
    documents = load_documents()

    documents.append({
        "id": document_id,
        "name": filename
    })

    save_documents(documents)

    return {
        "id": document_id,
        "chunks": len(chunks)
    }


# --------------------------------------------------
# 15. GET DOCUMENTS API
# --------------------------------------------------

@app.get("/documents")
def get_documents():

    return load_documents()


# --------------------------------------------------
# 16. RETRIEVE RELEVANT DOCUMENT CHUNKS
# --------------------------------------------------

def retrieve_documents(question):

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Convert question into embedding
    question_embedding = embedding_model.encode(
        [question]
    ).tolist()

    # Retrieve the three closest chunks
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(3, total_chunks),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    if results["documents"] and results["documents"][0]:

        for i, chunk in enumerate(results["documents"][0]):

            metadata = results["metadatas"][0][i]

            distance = results["distances"][0][i]

            # Keep relevant chunks
            if distance <= 0.65:

                page_number = metadata.get("page", -1)

                if page_number == -1:
                    page_number = None

                retrieved_chunks.append({
                    "text": chunk,
                    "file": metadata["file_name"],
                    "page": page_number
                })

    return retrieved_chunks


# --------------------------------------------------
# 17. REWRITE FOLLOW-UP QUESTIONS
# --------------------------------------------------

def rewrite_followup_question(question, history):

    # If there is no previous conversation,
    # use the original question
    if not history:
        return question

    conversation_text = ""

    for message in history:

        conversation_text += (
            message["role"] + ": " +
            message["content"] + "\n"
        )

    prompt = f"""
You are a question rewriting assistant.

Use the conversation history to understand
the latest question.

Rewrite the latest question as a complete,
standalone question.

Do not answer the question.
Do not add new facts.
Return only the rewritten question.

Conversation history:
{conversation_text}

Latest question:
{question}
"""

    try:

        response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        rewritten_question = (
            response["message"]["content"].strip()
        )

        if rewritten_question:
            return rewritten_question

    except Exception:
        pass

    # If rewriting fails, use the original question
    return question


# --------------------------------------------------
# MOCK CRM API
# --------------------------------------------------

customers = {
    1: {
        "name": "Arun",
        "plan": "Basic",
        "email": "arun@example.com",
        "city": "Chennai"
    },
    2: {
        "name": "Priya",
        "plan": "Premium",
        "email": "priya@example.com",
        "city": "Bangalore"
    },
    3: {
        "name": "Rahul",
        "plan": "Standard",
        "email": "rahul@example.com",
        "city": "Mumbai"
    },
    4: {
        "name": "Divya",
        "plan": "Gold",
        "email": "divya@example.com",
        "city": "Chennai"
    },
    5: {
        "name": "Karthik",
        "plan": "Basic",
        "email": "karthik@example.com",
        "city": "Hyderabad"
    }
}


@app.get("/customers/{customer_id}")
def get_customer(customer_id: int):

    if customer_id not in customers:

        raise HTTPException(
            status_code=404,
            detail="Customer not found"
        )

    return {
        "customer_id": customer_id,
        **customers[customer_id]
    }


# --------------------------------------------------
# CREATE REQUEST SESSION WITH RETRIES
# --------------------------------------------------

crm_session = requests.Session()

retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

crm_session.mount("http://", adapter)
crm_session.mount("https://", adapter)


# --------------------------------------------------
# CRM TOOL FUNCTION
# --------------------------------------------------

def get_customer_details(customer_id):

    crm_url = (
        f"http://127.0.0.1:8000/customers/{customer_id}"
    )

    try:

        response = crm_session.get(
            crm_url,
            timeout=5
        )

        if response.status_code == 404:
            return {
                "error": "Customer not found. Check the customer ID."
            }

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:

        return {
            "error": "CRM request timed out. Please try again later."
        }

    except requests.exceptions.RequestException:

        return {
            "error": "CRM service is unavailable. Please try again later."
        }


# --------------------------------------------------
# TOOL DEFINITION FOR OLLAMA
# --------------------------------------------------

crm_tool = {
    "type": "function",
    "function": {
        "name": "get_customer_details",
        "description": "Get customer details from the CRM using customer ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "integer",
                    "description": "The ID of the customer"
                }
            },
            "required": ["customer_id"]
        }
    }
}


# --------------------------------------------------
# 18. CHAT API
# --------------------------------------------------


# --------------------------------------------------
# CHAT API WITH DOCUMENTS AND CRM TOOL
# --------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.message.strip()
    session_id = request.session_id.strip()

    if not question or not session_id:
        raise HTTPException(
            status_code=422,
            detail="Message and session ID cannot be empty"
        )

    # Get previous conversation history
    history = chat_memory.get(session_id, [])
    previous_messages = history[-5:]

    # Rewrite follow-up question
    search_question = rewrite_followup_question(
        question,
        previous_messages
    )

    # Search uploaded documents
    retrieved_chunks = retrieve_documents(search_question)

    # Prepare document context
    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nSource: {chunk['file']}\n"
            f"Page: {chunk['page'] if chunk['page'] is not None else 'N/A'}\n"
            f"Content: {chunk['text']}\n"
        )

    # System instructions
    system_prompt = f"""
You are a helpful assistant connected to two sources:

1. Company documents
2. A customer CRM system

Rules:

1. If the user asks about a customer, customer ID,
   customer name, plan, email or city, use the
   get_customer_details tool.

2. Do not invent customer information.

3. If the CRM tool returns an error, explain the
   error clearly to the user.

4. For questions about company documents, answer
   only using the document context below.

5. If the document context does not contain the
   answer, reply exactly: I don't know.

6. Do not invent facts.

Document context:

{context}
"""

    # Prepare messages
    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(previous_messages)

    messages.append({
        "role": "user",
        "content": question
    })

    try:

        # Ask Ollama whether it needs to call a tool
        response = ollama.chat(
            model="qwen2.5:3b",
            messages=messages,
            tools=[crm_tool]
        )

        # Check whether the model requested a tool
        if response.message.tool_calls:

            # Add assistant tool call to conversation
            messages.append(response.message)

            for tool_call in response.message.tool_calls:

                tool_name = tool_call.function.name
                arguments = tool_call.function.arguments

                if tool_name == "get_customer_details":

                    customer_id = arguments["customer_id"]

                    # Execute CRM tool
                    tool_result = get_customer_details(
                        customer_id
                    )

                    # Send tool result back to Ollama
                    messages.append({
                        "role": "tool",
                        "content": json.dumps(tool_result),
                        "tool_name": tool_name
                    })

            # Ask Ollama to prepare the final answer
            response = ollama.chat(
                model="qwen2.5:3b",
                messages=messages,
                tools=[crm_tool]
            )

        answer = response.message.content.strip()

        # Save conversation history
        history.append({
            "role": "user",
            "content": question
        })

        history.append({
            "role": "assistant",
            "content": answer
        })

        chat_memory[session_id] = history[-5:]

        # Prepare source list
        sources = []

        for chunk in retrieved_chunks:

            source = {
                "file": chunk["file"],
                "page": chunk["page"]
            }

            if source not in sources:
                sources.append(source)

        return {
            "answer": answer,
            "sources": sources
        }

    except Exception as error:

        print("Chat error:", error)

        raise HTTPException(
            status_code=503,
            detail="Could not process the chat request. Check Ollama and CRM."
        )


    # Get previous conversation history
    history = chat_memory.get(session_id, [])

    # Keep the previous five messages
    previous_messages = history[-5:]

    # Rewrite the question using previous history
    search_question = rewrite_followup_question(
        question,
        previous_messages
    )

    # Retrieve documents using the rewritten question
    retrieved_chunks = retrieve_documents(
        search_question
    )

    # Return I don't know if no relevant information exists
    if not retrieved_chunks:

        answer = "I don't know"

        history.append({
            "role": "user",
            "content": question
        })

        history.append({
            "role": "assistant",
            "content": answer
        })

        chat_memory[session_id] = history[-5:]

        return {
            "answer": answer,
            "sources": []
        }

    # Prepare document context
    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\nSource: {chunk['file']}\n"
            f"Page: {chunk['page'] if chunk['page'] is not None else 'N/A'}\n"
            f"Content: {chunk['text']}\n"
        )

    # Create system prompt
    system_prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using only the information
provided in the document context below.

Document context:

{context}

Rules:

1. Use only the provided document information.
2. Do not invent facts or information.
3. If the answer is not available in the context,
   reply exactly: I don't know.
4. Give a clear and simple answer.
5. Conversation history can help understand follow-up
   questions, but document context is the source of facts.
"""

    # Prepare messages for Ollama
    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Add previous conversation messages
    messages.extend(previous_messages)

    # Add current question
    messages.append({
        "role": "user",
        "content": question
    })

    # Generate answer using Ollama
    try:

        response = ollama.chat(
            model="qwen2.5:3b",
            messages=messages
        )

        answer = response["message"]["content"].strip()

    except Exception:

        raise HTTPException(
            status_code=503,
            detail="Could not connect to Ollama. Check that Ollama is running."
        )

    # Save current conversation
    history.append({
        "role": "user",
        "content": question
    })

    history.append({
        "role": "assistant",
        "content": answer
    })

    # Keep only the last five messages
    chat_memory[session_id] = history[-5:]

    # Prepare source information
    sources = []

    for chunk in retrieved_chunks:

        source = {
            "file": chunk["file"],
            "page": chunk["page"]
        }

        if source not in sources:
            sources.append(source)

    return {
        "answer": answer,
        "sources": sources
    }
