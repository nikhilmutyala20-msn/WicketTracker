from datetime import datetime
from pydantic import BaseModel, EmailStr, Field, ConfigDict
class RegisterIn(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
class LoginIn(BaseModel):
    email: EmailStr
    password: str
class UserOut(BaseModel):
    id: int
    name: str
    email: EmailStr
    model_config = ConfigDict(from_attributes=True)
class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
class MatchIn(BaseModel):
    team_a: str = Field(min_length=1, max_length=100)
    team_b: str = Field(min_length=1, max_length=100)
    overs: int = Field(ge=1, le=100)
class MatchOut(BaseModel):
    id: int
    team_a: str
    team_b: str
    overs: int
    status: str
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)
