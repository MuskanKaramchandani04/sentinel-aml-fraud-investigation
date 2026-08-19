from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: str
    timestamp: datetime
    account_id: str
    beneficiary_id: str
    amount: float = Field(gt=0)
    currency: str = "AED"
    transaction_type: str
    channel: str
    country: str
    is_new_beneficiary: int = Field(ge=0, le=1)
    device_age_days: int = Field(ge=0)
    transactions_1h: int = Field(ge=0)
    transactions_24h: int = Field(ge=0)
    avg_amount_30d: float = Field(gt=0)
    account_age_days: int = Field(ge=0)


class CaseDecision(BaseModel):
    decision: Literal["escalated", "closed_false_positive", "more_information_required"]
    analyst: str = Field(min_length=2)
    notes: str = Field(min_length=3)

