from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, DECIMAL
from sqlalchemy.orm import declarative_base, sessionmaker
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions
import pypdf
import docx
import io
import os
import uuid

# Load environment variables
load_dotenv()

# GenAI & Embedding Configuration
GENAI_API_KEY = os.getenv("GENAI_API_KEY")
GENAI_BASE_URL = os.getenv("GENAI_BASE_URL")
GENAI_MODEL = os.getenv("GENAI_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

llm_client = OpenAI(
    api_key=GENAI_API_KEY,
    base_url=GENAI_BASE_URL
)

# ChromaDB Configuration (Persistent Local Storage + text-embedding-3-small)
chroma_client = chromadb.PersistentClient(path="./chroma_db")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=GENAI_API_KEY,
    api_base=GENAI_BASE_URL,
    model_name=EMBEDDING_MODEL
)

collection = chroma_client.get_or_create_collection(
    name="company_docs",
    embedding_function=openai_ef
)

# Database Configuration
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Database Model
class Employee(Base):
    __tablename__ = "employees"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    age = Column(Integer)
    salary = Column(DECIMAL(10, 2))
    designation = Column(String(50))

# Pydantic Models
class EmployeeCreate(BaseModel):
    name: str
    age: int
    salary: float
    designation: str

class EmployeeUpdate(BaseModel):
    name: str
    age: int
    salary: float
    designation: str

class ChatRequest(BaseModel):
    prompt: str

# FastAPI App
app = FastAPI(title="Employee Management & RAG API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper: Extract Text & Split into Chunks
def extract_and_chunk(file_bytes: bytes, filename: str, chunk_size: int = 500, overlap: int = 50):
    text = ""
    if filename.endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
    elif filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(file_bytes))
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif filename.endswith(".txt"):
        text = file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT.")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks

# Serve Frontend
@app.get("/")
async def home():
    return FileResponse("index.html")

# --- CRUD ROUTES ---
@app.get("/employees")
def get_employees():
    db = SessionLocal()
    employees = db.query(Employee).all()
    result = [
        {
            "id": emp.id,
            "name": emp.name,
            "age": emp.age,
            "salary": float(emp.salary),
            "designation": emp.designation
        }
        for emp in employees
    ]
    db.close()
    return result

@app.get("/employees/{emp_id}")
def get_employee(emp_id: int):
    db = SessionLocal()
    employee = db.query(Employee).filter(Employee.id == emp_id).first()
    db.close()
    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")
    return {
        "id": employee.id,
        "name": employee.name,
        "age": employee.age,
        "salary": float(employee.salary),
        "designation": employee.designation
    }

@app.post("/employees")
def create_employee(employee: EmployeeCreate):
    db = SessionLocal()
    new_employee = Employee(
        name=employee.name,
        age=employee.age,
        salary=employee.salary,
        designation=employee.designation
    )
    db.add(new_employee)
    db.commit()
    db.refresh(new_employee)
    db.close()
    return {"message": "Employee created", "id": new_employee.id}

@app.put("/employees/{emp_id}")
def update_employee(emp_id: int, employee: EmployeeUpdate):
    db = SessionLocal()
    emp = db.query(Employee).filter(Employee.id == emp_id).first()
    if not emp:
        db.close()
        raise HTTPException(status_code=404, detail="Employee not found")
    emp.name = employee.name
    emp.age = employee.age
    emp.salary = employee.salary
    emp.designation = employee.designation
    db.commit()
    db.close()
    return {"message": "Employee updated"}

@app.delete("/employees/{emp_id}")
def delete_employee(emp_id: int):
    db = SessionLocal()
    emp = db.query(Employee).filter(Employee.id == emp_id).first()
    if not emp:
        db.close()
        raise HTTPException(status_code=404, detail="Employee not found")
    db.delete(emp)
    db.commit()
    db.close()
    return {"message": "Employee deleted"}

# --- RAG DOCUMENT UPLOAD ROUTE ---
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        chunks = extract_and_chunk(file_bytes, file.filename.lower())

        if not chunks:
            raise HTTPException(status_code=400, detail="No readable text found in the document.")

        ids = [f"{file.filename}_{uuid.uuid4().hex[:8]}" for _ in chunks]
        metadatas = [{"source": file.filename} for _ in chunks]

        collection.add(
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )

        return {
            "message": f"Indexed '{file.filename}' ({len(chunks)} chunks stored in ChromaDB)."
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- COMBINED SQL + CHROMADB RAG CHATBOT ENDPOINT ---
@app.post("/chat")
def chatbot(request: ChatRequest):
    db = SessionLocal()
    try:
        # 1. Fetch Live Employee Data from TiDB/MySQL
        employees = db.query(Employee).all()
        employee_data = [
            {
                "id": emp.id,
                "name": emp.name,
                "age": emp.age,
                "salary": float(emp.salary),
                "designation": emp.designation
            }
            for emp in employees
        ]

        # 2. Retrieve Relevant Document Chunks from ChromaDB
        doc_context = "No uploaded documents found."
        if collection.count() > 0:
            results = collection.query(
                query_texts=[request.prompt],
                n_results=min(3, collection.count())
            )
            retrieved_docs = results.get("documents", [[]])[0]
            retrieved_meta = results.get("metadatas", [[]])[0]

            formatted_chunks = []
            for doc, meta in zip(retrieved_docs, retrieved_meta):
                formatted_chunks.append(f"[Source: {meta.get('source', 'Unknown')}]\n{doc}")
            doc_context = "\n\n---\n\n".join(formatted_chunks)

        # 3. Combine Both Contexts in System Prompt
        system_prompt = f"""
        You are an Employee Management & Company Policy Assistant.
        Answer user questions strictly using the live Employee Directory Data AND the Uploaded Company Documents provided below.

        Rules & Behavior:
        - Be concise, polite, and direct.
        - Format all salaries with commas and two decimal places (e.g., ₹75,000.00).
        - When answering from uploaded documents, mention the document source name if helpful.
        - If the answer is not in the Employee Data or Uploaded Documents, politely state that you do not have that information.
        - Do not invent or assume information.

        === LIVE EMPLOYEE DIRECTORY DATA ===
        {employee_data}

        === RELEVANT UPLOADED DOCUMENT EXCERPTS ===
        {doc_context}
        """

        response = llm_client.chat.completions.create(
            model=GENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.prompt}
            ],
            temperature=0.2
        )

        return {"response": response.choices[0].message.content}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

@app.get("/health")
def health():
    return {
        "message": "Connected to TiDB",
        "indexed_chunks": collection.count()
    }
