from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# Input/Output models for tools

class AddInput(BaseModel):
    a: int
    b: int

class AddOutput(BaseModel):
    result: int

class SqrtInput(BaseModel):
    a: int

class SqrtOutput(BaseModel):
    result: float

class StringsToIntsInput(BaseModel):
    string: str

class StringsToIntsOutput(BaseModel):
    ascii_values: List[int]

class ExpSumInput(BaseModel):
    int_list: List[int]

class ExpSumOutput(BaseModel):
    result: float

# Web operations models

class ProcessUrlInput(BaseModel):
    url: str

class ProcessUrlOutput(BaseModel):
    url: str
    status: str
    added: int
    title: Optional[str] = None

class SearchWebInput(BaseModel):
    query: str
    top_k: int = 5

class SearchResult(BaseModel):
    url: str
    fragment_url: str
    title: str
    snippet: str
    score: float

class SearchWebOutput(BaseModel):
    results: List[SearchResult]

class ListIndexedUrlsInput(BaseModel):
    pass

class IndexedUrl(BaseModel):
    url: str
    title: str
    chunks: int

class ListIndexedUrlsOutput(BaseModel):
    urls: List[IndexedUrl]

class HighlightContentInput(BaseModel):
    url: str
    query: str

class HighlightContentOutput(BaseModel):
    html: str
    highlighted_text: str
