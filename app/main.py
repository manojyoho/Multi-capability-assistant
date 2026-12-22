
import os
import json
from pathlib import Path
from io import BytesIO

import psycopg2
import requests
import fitz
import chromadb
import ollama

from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from docx import Document
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. ENVIRONMENT SETTINGS
# --------------------------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_FILE = BASE_DIR / "documents.json"
CHROMA_PATH = BASE_DIR / "chroma_db"

MODEL_NAME = "qwen2.5:3b"


# --------------------------------------------------
# 2. CREATE FASTAPI APP
# --------------------------------------------------

app = FastAPI(title="Multi Capability Assistant")


# --------------------------------------------------
# 3. DATABASE CONNECTION
# --------------------------------------------------

def get_db_connection():

    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )


# --------------------------------------------------
# 4. DATABASE TOOL 1: GET ORDER STATUS
# --------------------------------------------------

def get_order_status(order_id):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()
        cursor = connection.cursor()

        query = """
            SELECT id, customer_id, status,
                   shipped_date, delivery_status
            FROM orders
            WHERE id = %s
        """

        cursor.execute(query, (order_id,))
        order = cursor.fetchone()

        if order is None:
            return {
                "message": f"Order {order_id} was not found."
            }

        return {
            "order_id": order[0],
            "customer_id": order[1],
            "status": order[2],
            "shipped_date": str(order[3]) if order[3] else None,
            "delivery_status": order[4]
        }

    except psycopg2.Error:
        return {
            "error": "Could not retrieve order information from the database."
        }

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# --------------------------------------------------
# 5. DATABASE TOOL 2: GET CUSTOMER ORDERS
# --------------------------------------------------

def get_customer_orders(customer_id):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()
        cursor = connection.cursor()

        query = """
            SELECT id, ordered_at, amount, status,
                   shipped_date, delivery_status
            FROM orders
            WHERE customer_id = %s
            ORDER BY ordered_at DESC
        """

        cursor.execute(query, (customer_id,))
        orders = cursor.fetchall()

        if not orders:
            return {
                "message": f"No orders found for customer {customer_id}."
            }

        result = []

        for order in orders:

            result.append({
                "order_id": order[0],
                "ordered_at": str(order[1]),
                "amount": float(order[2]),
                "status": order[3],
                "shipped_date": str(order[4]) if order[4] else None,
                "delivery_status": order[5]
            })

        return result

    except psycopg2.Error:
        return {
            "error": "Could not retrieve customer orders from the database."
        }

    finally:

        if cursor:
            cursor.close()

        if connection:
            connection.close()


# --------------------------------------------------
# 6. PYDANTIC MODELS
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
# 7. LOAD EMBEDDING MODEL
# --------------------------------------------------

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# 8. CONNECT TO CHROMADB
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_or_create_collection(
    name="uploaded_documents_v2",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 9. CHAT MEMORY
# --------------------------------------------------

chat_memory = {}


# --------------------------------------------------
# 10. DOCUMENT FUNCTIONS
# --------------------------------------------------

def load_documents():

    if DOCUMENTS_FILE.exists():

        with open(DOCUMENTS_FILE, "r") as file:
            return json.load(file)

    return []


def save_documents(documents):

    with open(DOCUMENTS_FILE, "w") as file:
        json.dump(documents, file, indent=4)


def extract_pdf_text(file_bytes):

    pdf = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(pdf, start=1):

        pages.append({
            "page": page_number,
            "text": page.get_text()
        })

    pdf.close()

    return pages


def extract_docx_text(file_bytes):

    document = Document(BytesIO(file_bytes))

    text = ""

    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"

    return text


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


def create_pdf_chunks(pages):

    chunks = []

    for page in pages:

        page_chunks = create_chunks(page["text"])

        for chunk in page_chunks:

            chunks.append({
                "text": chunk,
                "page": page["page"]
            })

    return chunks


def generate_document_id():

    documents = load_documents()

    return f"d{len(documents) + 1}"


# --------------------------------------------------
# 11. UPLOAD DOCUMENT API
# --------------------------------------------------

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):

    filename = file.filename

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="File name is missing"
        )

    extension = Path(filename).suffix.lower()

    if extension not in [".pdf", ".docx"]:

        raise HTTPException(
            status_code=415,
            detail="Only PDF and DOCX files are supported"
        )

    file_bytes = await file.read()

    if extension == ".pdf":

        pages = extract_pdf_text(file_bytes)
        chunks = create_pdf_chunks(pages)

    else:

        text = extract_docx_text(file_bytes)
        docx_chunks = create_chunks(text)

        chunks = [
            {"text": chunk, "page": None}
            for chunk in docx_chunks
        ]

    if not chunks:

        raise HTTPException(
            status_code=400,
            detail="No text found in the uploaded document"
        )

    document_id = generate_document_id()

    chunk_texts = [
        chunk["text"] for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        chunk_texts
    ).tolist()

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

    chunk_ids = [
        f"{document_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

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
# 12. GET DOCUMENTS API
# --------------------------------------------------

@app.get("/documents")
def get_documents():

    return load_documents()


# --------------------------------------------------
# 13. RETRIEVE DOCUMENT CHUNKS
# --------------------------------------------------

def retrieve_documents(question):

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    question_embedding = embedding_model.encode(
        [question]
    ).tolist()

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
# 14. REWRITE FOLLOW-UP QUESTIONS
# --------------------------------------------------

def rewrite_followup_question(question, history):

    if not history:
        return question

    conversation_text = ""

    for message in history:

        conversation_text += (
            message["role"] + ": " +
            message["content"] + "\n"
        )

    prompt = f"""
Rewrite the latest question as a complete standalone question.

Use the conversation history to understand it.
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
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        rewritten_question = response.message.content.strip()

        if rewritten_question:
            return rewritten_question

    except Exception:
        pass

    return question


# --------------------------------------------------
# 15. MOCK CRM CUSTOMER DATA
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
# 16. CRM REQUEST SESSION WITH RETRIES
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
# 17. CRM TOOL FUNCTION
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
# 18. OLLAMA TOOL DEFINITIONS
# --------------------------------------------------

crm_tool = {
    "type": "function",
    "function": {
        "name": "get_customer_details",
        "description": "Get customer details from CRM using customer ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "integer",
                    "description": "Customer ID"
                }
            },
            "required": ["customer_id"]
        }
    }
}


get_order_status_tool = {
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Get the shipping and delivery status of an order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "integer",
                    "description": "Order ID"
                }
            },
            "required": ["order_id"]
        }
    }
}


get_customer_orders_tool = {
    "type": "function",
    "function": {
        "name": "get_customer_orders",
        "description": "Get all orders belonging to a customer.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "integer",
                    "description": "Customer ID"
                }
            },
            "required": ["customer_id"]
        }
    }
}


# All available tools
available_tools = [
    crm_tool,
    get_order_status_tool,
    get_customer_orders_tool
]


# --------------------------------------------------
# 19. CHAT API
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

    history = chat_memory.get(session_id, [])
    previous_messages = history[-5:]

    search_question = rewrite_followup_question(
        question,
        previous_messages
    )

    retrieved_chunks = retrieve_documents(search_question)

    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\nSource: {chunk['file']}\n"
            f"Page: {chunk['page'] if chunk['page'] is not None else 'N/A'}\n"
            f"Content: {chunk['text']}\n"
        )

    system_prompt = f"""
You are a helpful company assistant connected to:

1. Company documents
2. Customer CRM
3. PostgreSQL order database

TOOL RULES:

1. For customer details such as name, plan, email or city,
   use get_customer_details.

2. For a question about one specific order's status,
   shipping date or delivery status, use get_order_status.

3. For a question asking for all orders belonging to a customer,
   use get_customer_orders.

4. Never write SQL or invent database results.
   The database tools execute fixed, safe queries.

5. Use the result returned by the tool to answer.
   If a tool returns an error, explain it clearly.

DOCUMENT RULES:

1. For company policy and document questions, use the
   document context below.

2. Answer document questions only using the provided context.

3. If the document context does not contain the answer,
   reply exactly: I don't know.

4. Do not invent facts.

Document context:

{context}
"""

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

        # Ask Ollama to answer or select a tool
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            tools=available_tools
        )

        # Allow the model to call tools
        tool_rounds = 0

        while response.message.tool_calls and tool_rounds < 3:

            messages.append(response.message)

            for tool_call in response.message.tool_calls:

                tool_name = tool_call.function.name
                arguments = tool_call.function.arguments

                print("Tool selected:", tool_name)
                print("Tool arguments:", arguments)

                # Execute the selected tool
                if tool_name == "get_customer_details":

                    tool_result = get_customer_details(
                        arguments["customer_id"]
                    )

                elif tool_name == "get_order_status":

                    tool_result = get_order_status(
                        arguments["order_id"]
                    )

                elif tool_name == "get_customer_orders":

                    tool_result = get_customer_orders(
                        arguments["customer_id"]
                    )

                else:

                    tool_result = {
                        "error": "Unknown tool requested."
                    }

                # Send the result back to Ollama
                messages.append({
                    "role": "tool",
                    "content": json.dumps(tool_result),
                    "tool_name": tool_name
                })

            # Ask Ollama to prepare the final answer
            response = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=available_tools
            )

            tool_rounds += 1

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

        # Prepare document sources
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
            detail="Could not process the chat request. Check Ollama, CRM and PostgreSQL."
        )
