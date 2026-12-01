"""Shared application exceptions for controlled operation flow."""

from __future__ import annotations


class OperationCancelledError(Exception):
    """Raised when a long-running operation is cancelled cooperatively."""
