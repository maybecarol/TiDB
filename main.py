from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String, DECIMAL
from sqlalchemy.orm import declarative_base, sessionmaker
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# Create SQLAlchemy engine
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

@app.get("/")
async def home():
    return FileResponse("index.html")

# Get all employees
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

# Get employee by ID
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

# Create employee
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

# Update employee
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

# Delete employee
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

@app.get("/health")
def health():
    return {"message": "Connected to TiDB"}
