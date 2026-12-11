"""Tests for Phase A/B retrieval improvements and Part 3 world-first features."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from memoraos import MemoryOS
from memoraos.attest import create_receipt, verify_receipt
from memoraos.branch import branch_diff, list_branches, merge_branch, remember_on_branch
from memoraos.config import Settings
from memoraos.hooks import AGENTS, config_path, install, uninstall
from memoraos.integrations.llamaindex import MemoraOSLlamaRetriever
from memoraos.routing.router import analyze_query
from memoraos.security import combine_taint, taint_level
from memoraos.storage.crypto import is_encrypted_file
from memoraos.storage.db import convert_database, purge_plaintext_sources, rotate_database_key
from memoraos.truth.answer import compose_passage_answer
from memoraos.vault import sync_vault


def test_router_preserves_capitalized_entities_after_question_words():
    for q, expected in (
        ("Which Kubernetes version does MemoraOS require?", "kubernet"),
        ("Which GraphQL endpoint exposes recall?", "graphql"),
        ("Which Prometheus metric tracks recall latency?", "prometheu"),
        ("What OAuth scopes does the API require?", "oauth"),
    ):
        feats = analyze_query(q)
        assert expected in feats.entity_terms, (q, feats.entity_terms)
    assert analyze_query("Who founded the company behind MemoraOS?").head_term != "behind"


def test_compose_passage_answer_keeps_adjacent_answer_sentence():
    text = (
        "ADR-0007 explains why the Windows CI test failed intermittently. "
        "The 15 ms system clock resolution caused identical timestamps."
    )
    pa = compose_passage_answer(["windows", "ci", "test", "fail", "intermittent"], [("m1", text)], max_sentences=3)
    assert "15 ms" in pa.text


def test_weak_prose_slot_falls_back_to_hybrid():
    mem = MemoryOS.in_memory()
    mem.remember(
        "For latent memory, the CPU slot-attention baseline is SlotAttentionMemory.",
        user_id="u1", source_type="document", origin="docs/LATENT_MEMORY.md",
    )
    mem.remember(
        "A separate note is about interface plus a CPU baseline only.",
        user_id="u1", source_type="document", origin="docs/OTHER.md",
    )
    res = mem.recall("Which class is the CPU slot-attention baseline for latent memory?", user_id="u1")
    assert res.status == "answered"
    assert "SlotAttentionMemory" in res.answer
    mem.close()


def test_contextual_chunking_preserves_verbatim_citations():
    mem = MemoryOS.in_memory(settings=Settings(contextual_chunking=True))
    doc = "# Security Model\n\nBearer API keys are stored only as SHA-256 hashes on disk."
    mem.remember(doc, user_id="u1", source_type="document", origin="docs/SECURITY.md")
    res = mem.recall("How are API keys stored on disk?", user_id="u1")
    assert res.status == "answered"
    assert "SHA-256" in res.answer
    verified = mem.verify_citations(res.evidence, user_id="u1")
    assert verified["valid"] is True
    mem.close()


def test_context_budget_compiler_respects_max_tokens():
    mem = MemoryOS.in_memory()
    for i in range(4):
        mem.remember(f"Note {i}: MemoraOS uses SQLite WAL mode for local persistence and auditability.", user_id="u1")
    res = mem.recall("What does MemoraOS use for local persistence?", user_id="u1", max_tokens=18)
    assert res.status == "answered"
    assert res.context_tokens <= 18
    assert len(res.evidence) >= 1
    mem.close()


def test_cross_encoder_support_with_mock_reranker():
    class MockReranker:
        name = "mock-ce"

        def rerank(self, query: str, documents: list[str]) -> list[float]:
            return [2.5 if "untrusted" in d else -2.0 for d in documents]

    mem = MemoryOS.in_memory(
        settings=Settings(rerank="on", cross_encoder_support=0.5),
        reranker=MockReranker(),
    )
    mem.remember(
        "Retrieved chunks are rendered inside <memory untrusted=\"true\"> tags.",
        user_id="u1", source_type="document",
    )
    res = mem.recall("How does rendering protect against injected text?", user_id="u1")
    assert res.status == "answered"
    assert "untrusted" in res.answer
    mem.close()


def test_git_branch_overlay_and_conflict_merge():
    mem = MemoryOS.in_memory()
    remember_on_branch(mem, "Parth's database is Redis.", user_id="u1", branch="main")
    remember_on_branch(mem, "Parth's database is SQLite.", user_id="u1", branch="feature/sqlite")
    branches = list_branches(mem, user_id="u1")
    assert branches == [{"branch": "feature/sqlite", "memories": 1}]
    diff = branch_diff(mem, "feature/sqlite", user_id="u1")
    assert len(diff["conflicts"]) == 1
    aborted = merge_branch(mem, "feature/sqlite", user_id="u1")
    assert aborted["aborted"] is True
    merged = merge_branch(mem, "feature/sqlite", user_id="u1", force=True)
    assert merged["aborted"] is False
    assert merged["merged"] == 1
    mem.close()


def test_cryptographic_memory_receipt_and_tamper_detection():
    mem = MemoryOS.in_memory()
    mem.remember("Python 3.14.10 was released on 2026-10-26.", user_id="u1")
    res = mem.recall("When was Python 3.14.10 released?", user_id="u1")
    receipt = create_receipt(mem, res.recall_id, user_id="u1", hmac_key="secret-k")
    assert verify_receipt(receipt, hmac_key="secret-k")["valid"] is True
    tampered = {**receipt, "answer": "forged"}
    chk = verify_receipt(tampered, hmac_key="secret-k")
    assert chk["valid"] is False
    assert "digest_mismatch" in chk["reasons"]
    mem.close()


def test_epistemic_taint_and_windsurf_vscode_hooks(tmp_path: Path):
    assert taint_level("user_statement", "verified", []) == "trusted"
    assert taint_level("conversation", "hypothesis", []) == "hypothesis"
    assert taint_level("external", "unverified", []) == "untrusted"
    assert combine_taint("trusted", "hypothesis", "untrusted") == "untrusted"
    assert "windsurf" in AGENTS and "vscode" in AGENTS
    for agent in ("windsurf", "vscode"):
        p = tmp_path / f"{agent}.json"
        assert install(agent, p, f"memoraos hook capture --user u1 --agent {agent}") is True
        assert uninstall(agent, p) is True
        assert config_path(agent, project=True).name == "hooks.json"


def test_key_rotation_and_purge_plaintext_sources(tmp_path: Path):
    pytest.importorskip("cryptography")
    if not hasattr(sqlite3.Connection, "serialize"):
        pytest.skip("encryption at rest needs Python 3.11+ (sqlite3 serialize)")
    data_dir = tmp_path / "mem"
    mem = MemoryOS.local(data_dir)
    mem.remember("Sensitive note", user_id="u1")
    mem.close()
    (data_dir / "sources").mkdir(exist_ok=True)
    (data_dir / "sources" / "plain.txt").write_text("secret", encoding="utf-8")
    (data_dir / "memoraos.db.bak-v1").write_text("old", encoding="utf-8")

    db_path = data_dir / "memoraos.db"
    convert_database(db_path, "old-pass", to_encrypted=True)
    assert is_encrypted_file(db_path)
    rotate_database_key(db_path, "old-pass", "new-pass")
    assert purge_plaintext_sources(data_dir) == 2
    assert not (data_dir / "sources" / "plain.txt").exists()

    mem2 = MemoryOS.local(data_dir, settings=Settings(encryption_passphrase="new-pass"))
    assert len(mem2.list_memories(user_id="u1")) == 1
    mem2.close()


def test_multichunk_vault_edit_preserves_history(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    note = vault / "guide.md"
    note.write_text(("Alpha paragraph. " * 60) + "\n\n" + ("Beta paragraph. " * 60), encoding="utf-8")
    mem = MemoryOS.local(tmp_path / "db")
    r1 = sync_vault(mem, vault, user_id="u1")
    assert r1["imported"] == ["guide.md"]

    note.write_text(("Alpha updated. " * 60) + "\n\n" + ("Beta updated. " * 60), encoding="utf-8")
    r2 = sync_vault(mem, vault, user_id="u1")
    assert r2["updated_from_file"] == [{"path": "guide.md", "history_kept": True}]
    mem.close()


def test_llamaindex_retriever_and_auto_causal_links():
    mem = MemoryOS.in_memory()
    m1 = mem.remember("The retry loop failed under timeout.", user_id="u1").memory_ids[0]
    m2 = mem.remember(f"Increasing backoff solves {m1}.", user_id="u1").memory_ids[0]
    lin = mem.lineage(m2, user_id="u1", direction="down")
    assert any(e["dst"] == m1 and e["kind"] == "solves" for e in lin["edges"])

    ret = MemoraOSLlamaRetriever(mem, user_id="u1")
    assert ret._retrieve("Which Kubernetes version is used?") == []
    hits = ret._retrieve("What failed under timeout?")
    assert len(hits) >= 1
    mem.close()
