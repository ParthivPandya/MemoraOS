"""Cryptographic Memory Receipts: selective-disclosure proofs of what an AI knew at a point in time."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from .engine import MemoryOS, NotFoundError
from .util import sha256

ENV_RECEIPT_KEY = "MEMORAOS_RECEIPT_KEY"
RECEIPT_FORMAT = "memoraos-receipt-v1"


def _canonical(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def create_receipt(
    engine: MemoryOS, recall_id: str, *, user_id: str, tenant_id: str = "default", hmac_key: str | None = None
) -> dict[str, Any]:
    """Build a standalone, selectively-disclosed cryptographic receipt for ``recall_id``."""
    row = engine.db.one(
        "SELECT * FROM retrieval_log WHERE id=? AND tenant_id=? AND user_id=?", (recall_id, tenant_id, user_id)
    )
    if not row:
        raise NotFoundError(recall_id)
    ev_ids = json.loads(row["evidence_ids"] or "[]")
    items: list[dict[str, Any]] = []
    for mid in ev_ids:
        m = engine.db.one(
            "SELECT m.id, m.source_id, m.original_content, m.effective_at, m.created_at, m.version, s.content_hash AS source_hash"
            " FROM memories m JOIN sources s ON s.id = m.source_id WHERE m.id=? AND m.tenant_id=?",
            (mid, tenant_id),
        )
        if not m:
            continue
        items.append({
            "memory_id": m["id"],
            "source_id": m["source_id"],
            "source_sha256": m["source_hash"],
            "content_sha256": sha256(m["original_content"]),
            "effective_at": m["effective_at"],
            "recorded_at": m["created_at"],
            "version": m["version"],
        })
    head = engine.db.one("SELECT seq, hash FROM events WHERE ts<=? ORDER BY seq DESC LIMIT 1", (row["ts"],))
    if not head:
        head = engine.db.one("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1")
    body = {
        "format": RECEIPT_FORMAT,
        "recall_id": recall_id,
        "recorded_at": row["ts"],
        "as_of": row["as_of"],
        "query": row["query"],
        "status": row["status"],
        "answer": row["answer"],
        "strategy": row["strategy"],
        "chain_seq": head["seq"] if head else 0,
        "chain_head_hash": head["hash"] if head else "genesis",
        "evidence": items,
    }
    digest = sha256(_canonical(body))
    receipt = {**body, "receipt_sha256": digest}
    if hmac_key:
        sig = hmac.new(hmac_key.encode("utf-8"), digest.encode("utf-8"), hashlib.sha256).hexdigest()
        receipt["hmac_sha256"] = sig
    return receipt


def verify_receipt(receipt: dict[str, Any], *, hmac_key: str | None = None) -> dict[str, Any]:
    """Verify a receipt's internal digest and optional HMAC signature offline."""
    reasons: list[str] = []
    if receipt.get("format") != RECEIPT_FORMAT:
        reasons.append("unsupported_format")
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "hmac_sha256")}
    expected = sha256(_canonical(body))
    if receipt.get("receipt_sha256") != expected:
        reasons.append("digest_mismatch")
    if hmac_key is not None:
        sig = receipt.get("hmac_sha256")
        expected_sig = hmac.new(hmac_key.encode("utf-8"), expected.encode("utf-8"), hashlib.sha256).hexdigest()
        if not sig or not hmac.compare_digest(str(sig), expected_sig):
            reasons.append("signature_mismatch")
    return {"valid": not reasons, "reasons": reasons, "recall_id": receipt.get("recall_id"), "chain_seq": receipt.get("chain_seq")}
