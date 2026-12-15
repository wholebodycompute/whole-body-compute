"""Composite `ShieldTelemetryLedger` class for Organ 05 Blood-Brain Barrier telemetry."""

from __future__ import annotations

from .ledger_proxy import _ShieldLedgerProxyMixin
from .ledger_reconcile import _ShieldLedgerReconcileMixin
from .ledger_summary import _ShieldLedgerSummaryMixin
from .ledger_write import _ShieldLedgerWriteMixin


class ShieldTelemetryLedger(
    _ShieldLedgerWriteMixin,
    _ShieldLedgerReconcileMixin,
    _ShieldLedgerProxyMixin,
    _ShieldLedgerSummaryMixin,
):
    """
    Sub-2ms, thread-safe SQLite WAL ledger for Organ 05 Blood-Brain Barrier savings events.
    """
