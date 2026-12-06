"""Hierarchical dot-delimited path lock matching utilities."""

from __future__ import annotations

from collections.abc import Sequence

from videoref3d.schema.models import LockEntry, PatchOp


def _has_locked_descendant(path: str, locks: Sequence[LockEntry]) -> bool:
    """Return True if any lock targets a strict dot-delimited child under ``path``."""
    prefix = f"{path}."
    return any(lock.path.startswith(prefix) for lock in locks if lock.path)


def is_path_locked(path: str, locks: Sequence[LockEntry]) -> bool:
    """Check whether ``path`` matches any lock exactly or as a dot-delimited descendant.

    Examples:
        - Lock ``beat.b1`` blocks ``beat.b1`` and ``beat.b1.clip``, NOT ``beat.b10``.
        - Lock ``beat.b1.clip`` blocks ``beat.b1.clip``, NOT ``beat.b1.frames`` or ``beat.b1``.
    """
    target = path.strip()
    if not target:
        return False
    for lock in locks:
        locked = lock.path.strip()
        if not locked:
            continue
        if target == locked or target.startswith(f"{locked}."):
            return True
    return False


def filter_locked_ops(
    ops: Sequence[PatchOp], locks: Sequence[LockEntry]
) -> tuple[list[PatchOp], list[str]]:
    """Split ``ops`` into allowed operations and skipped locked paths.

    In addition to direct/ancestor locks via :func:`is_path_locked`, a ``remove``
    operation targeting an ancestor of a locked descendant is also skipped so child
    locks cannot be bypassed by deleting their parent container.
    """
    allowed: list[PatchOp] = []
    skipped_locked: list[str] = []
    for op in ops:
        target = op.path.strip()
        blocked = is_path_locked(target, locks) or (
            op.op == "remove" and _has_locked_descendant(target, locks)
        )
        if blocked:
            skipped_locked.append(op.path)
        else:
            allowed.append(op)
    return allowed, skipped_locked
