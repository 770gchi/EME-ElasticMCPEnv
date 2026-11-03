"""Canonical ecommerce entity schemas used by storage and transitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class OrderState:
    order_id: str
    user_id: str
    status: Literal["pending", "processing", "shipped", "delivered", "refunded"]
    total: float
    address: str
    days_since_delivery: int | None
    refund_risk: str
    refunded: bool
    version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UserState:
    user_id: str
    coupon_balance: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RefundRecord:
    refund_id: str
    order_id: str
    amount: float
    reason: str
    executor_type: str
    call_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CouponLedgerEntry:
    ledger_id: str
    user_id: str
    amount: float
    call_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

