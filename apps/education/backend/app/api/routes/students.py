from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/education", tags=["education"])


class StudentResponse(BaseModel):
    student_id: str
    name: str
    grade_level: str


@router.get("/students/{student_id}", response_model=StudentResponse)
def get_student(student_id: str) -> StudentResponse:
    # MOCK — replaced with database lookup later.
    return StudentResponse(
        student_id=student_id,
        name="Mock Student",
        grade_level="10",
    )