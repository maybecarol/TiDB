from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, DECIMAL
from sqlalchemy.orm import declarative_base, sessionmaker
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from openai import OpenAI
import os

# Load environment variables
load_dotenv()

# GenAI Configuration
GENAI_API_KEY = os.getenv("GENAI_API_KEY")
GENAI_BASE_URL = os.getenv("GENAI_BASE_URL")
GENAI_MODEL = os.getenv("GENAI_MODEL")

llm_client = OpenAI(
    api_key=GENAI_API_KEY,
    base_url=GENAI_BASE_URL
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

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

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
app = FastAPI(
    title="Employee Management API",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
@app.get("/")
async def home():
    return FileResponse("index.html")


# Get All Employees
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


# Get Employee By ID
@app.get("/employees/{emp_id}")
def get_employee(emp_id: int):
    db = SessionLocal()

    employee = (
        db.query(Employee)
        .filter(Employee.id == emp_id)
        .first()
    )

    db.close()

    if not employee:
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    return {
        "id": employee.id,
        "name": employee.name,
        "age": employee.age,
        "salary": float(employee.salary),
        "designation": employee.designation
    }


# Create Employee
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

    return {
        "message": "Employee created",
        "id": new_employee.id
    }


# Update Employee
@app.put("/employees/{emp_id}")
def update_employee(
    emp_id: int,
    employee: EmployeeUpdate
):
    db = SessionLocal()

    emp = (
        db.query(Employee)
        .filter(Employee.id == emp_id)
        .first()
    )

    if not emp:
        db.close()
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    emp.name = employee.name
    emp.age = employee.age
    emp.salary = employee.salary
    emp.designation = employee.designation

    db.commit()
    db.close()

    return {"message": "Employee updated"}


# Delete Employee
@app.delete("/employees/{emp_id}")
def delete_employee(emp_id: int):
    db = SessionLocal()

    emp = (
        db.query(Employee)
        .filter(Employee.id == emp_id)
        .first()
    )

    if not emp:
        db.close()
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    db.delete(emp)
    db.commit()
    db.close()

    return {"message": "Employee deleted"}


# AI Chatbot Endpoint
@app.post("/chat")
def chatbot(request: ChatRequest):
    db = SessionLocal()
    try:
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

        # 👇 ADD YOUR CUSTOM CHATBOT INSTRUCTIONS HERE
        system_prompt = f"""
        You are an Employee Management Assistant for this company's directory.
        Answer user questions strictly using the live Employee Data provided below.

        Rules & Behavior:
        - Be concise, polite, and direct.
        - Format all salaries with commas and two decimal places (e.g., ₹75,000.00).
        - If a user asks about an employee or detail not present in the data, politely state that you do not have that record.
        - Do not invent or assume employee information.
        - If asked unrelated questions (like general coding or trivia), remind the user that you only assist with employee directory records.

        Employee Data:
        {employee_data}
        """

        response = llm_client.chat.completions.create(
            model=GENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": request.prompt
                }
            ],
            temperature=0.2  # Keeps answers factual and grounded in your data
        )

        return {
            "response": response.choices[0].message.content
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    finally:
        db.close()  # Ensures the database connection always closes, even if the AI call fails


# Health Check
@app.get("/health")
def health():
    return {
        "message": "Connected to TiDB"
    }
