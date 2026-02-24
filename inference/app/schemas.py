from pydantic import BaseModel

class Passenger(BaseModel):
    pclass: int
    sex: int
    age: float
