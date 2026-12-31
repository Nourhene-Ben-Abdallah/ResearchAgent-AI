from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    mode: Literal["rag", "graphrag", "agentic"] = "rag"
