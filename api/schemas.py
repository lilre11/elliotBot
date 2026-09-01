from typing import List

from pydantic import BaseModel


class SymbolsResponse(BaseModel):
    stocks: List[str]
    crypto: List[str]
    forex: List[str]
