from pydantic import BaseModel

class Sample(BaseModel):
    lang: str
    score: int
    inst: str
    code: str
