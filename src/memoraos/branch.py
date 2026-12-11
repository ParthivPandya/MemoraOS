"""Copy-on-write Git-branch-scoped memory overlays with semantic contradiction checks on merge."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .engine import MemoryOS


def current_git_branch(repo: str | Path = ".") -> str | None:
    """Return the active Git branch name, or None when not in a Git repository or detached."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    name = out.stdout.decode("utf-8", "replace").strip()
    return None if not name or name == "HEAD" else name


def branch_project_id(branch: str) -> str:
    return f"branch:{branch}"


def remember_on_branch(
    engine: MemoryOS, text: str, *, user_id: str, branch: str, tenant_id: str = "default", **kw: Any
):
    """Store a memory isolated to ``branch`` (using project-level scope ``branch:<name>``)."""
    level = "user" if branch in ("main", "master") else "project"
    pid = None if level == "user" else branch_project_id(branch)
    md = {**(kw.pop("metadata", None) or {}), "git_branch": branch}
    return engine.remember(text, user_id=user_id, tenant_id=tenant_id, level=level, project_id=pid, metadata=md, **kw)


def list_branches(engine: MemoryOS, *, user_id: str, tenant_id: str = "default") -> list[dict[str, Any]]:
    rows = engine.db.query(
        "SELECT scope_id, COUNT(*) AS count FROM memories"
        " WHERE tenant_id=? AND user_id=? AND scope_level='project' AND scope_id LIKE 'branch:%' AND status='active'"
        " GROUP BY scope_id ORDER BY scope_id",
        (tenant_id, user_id),
    )
    return [{"branch": r["scope_id"].removeprefix("branch:"), "memories": r["count"]} for r in rows]


def branch_diff(
    engine: MemoryOS, branch: str, *, user_id: str, tenant_id: str = "default"
) -> dict[str, Any]:
    """Preview memories on ``branch`` and any contradictions they would introduce against ``main``."""
    pid = branch_project_id(branch)
    recs = engine.list_memories(user_id=user_id, tenant_id=tenant_id, project_id=pid, limit=500)
    branch_only = [r for r in recs if r.scope_level == "project"]
    main_facts = {(f.subject_key, f.slot or f.predicate): f.object_key for f in engine.facts(user_id=user_id, tenant_id=tenant_id) if f.polarity == "affirmed"}
    branch_facts = [f for f in engine.facts(user_id=user_id, tenant_id=tenant_id, project_id=pid) if f.polarity == "affirmed"]
    conflicts = []
    for f in branch_facts:
        key = (f.subject_key, f.slot or f.predicate)
        if key in main_facts and main_facts[key] != f.object_key:
            conflicts.append({
                "subject": f.subject, "slot": f.slot or f.predicate, "main_value": main_facts[key], "branch_value": f.object,
                "memory_id": f.memory_id,
            })
    return {"branch": branch, "memories": len(branch_only), "conflicts": conflicts}


def merge_branch(
    engine: MemoryOS, source_branch: str, *, target_branch: str = "main", user_id: str, tenant_id: str = "default",
    force: bool = False,
) -> dict[str, Any]:
    """Promote memories from ``source_branch`` into ``target_branch`` (default ``main``).

    Aborts without writing if semantic contradictions are detected against ``target_branch`` unless ``force=True``.
    """
    diff = branch_diff(engine, source_branch, user_id=user_id, tenant_id=tenant_id)
    if diff["conflicts"] and not force:
        return {"merged": 0, "aborted": True, "reason": "semantic_conflicts", "conflicts": diff["conflicts"]}
    pid = branch_project_id(source_branch)
    recs = [r for r in engine.list_memories(user_id=user_id, tenant_id=tenant_id, project_id=pid, limit=500) if r.scope_level == "project"]
    merged = 0
    for r in reversed(recs):
        remember_on_branch(
            engine, r.original_content, user_id=user_id, branch=target_branch, tenant_id=tenant_id,
            source_type=r.source_type, effective_at=r.effective_at, verification=r.verification,
            metadata={**r.metadata, "merged_from": source_branch},
        )
        merged += 1
    return {"merged": merged, "aborted": False, "source_branch": source_branch, "target_branch": target_branch, "conflicts": diff["conflicts"]}
