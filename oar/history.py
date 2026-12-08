"""Non-destructive undo/redo edit history with monotonic revision tracking."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

from oar.project import Project


@dataclass(frozen=True)
class HistoryEntry:
    """Single immutable project snapshot in an EditHistory timeline."""

    revision_id: int
    project: Project
    description: str

    def __post_init__(self) -> None:
        if isinstance(self.revision_id, bool) or not isinstance(self.revision_id, int) or self.revision_id <= 0:
            raise ValueError("revision_id must be a positive integer.")
        if not isinstance(self.project, Project):
            raise ValueError("project must be a Project instance.")
        if not isinstance(self.description, str):
            raise ValueError("description must be a string.")


class EditHistory:
    """Linear undo/redo stack with strictly increasing, never-reused revision IDs."""

    def __init__(
        self,
        initial_project: Project,
        description: str = "Abrir projeto",
    ) -> None:
        if not isinstance(initial_project, Project):
            raise ValueError("project must be a Project instance.")
        initial_entry = HistoryEntry(
            revision_id=initial_project.revision_id,
            project=deepcopy(initial_project),
            description=description,
        )
        self._entries: list[HistoryEntry] = [initial_entry]
        self._cursor: int = 0
        self._next_revision: int = initial_project.revision_id

    @property
    def current(self) -> HistoryEntry:
        return deepcopy(self._entries[self._cursor])

    @property
    def current_project(self) -> Project:
        return self.current.project

    @property
    def revision_id(self) -> int:
        return self._entries[self._cursor].revision_id

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return self._cursor < len(self._entries) - 1

    @property
    def undo_count(self) -> int:
        return self._cursor

    @property
    def redo_count(self) -> int:
        return len(self._entries) - 1 - self._cursor

    def commit(self, project: Project, description: str) -> HistoryEntry:
        """Record a new revision, invalidating any redo branch."""
        if not isinstance(project, Project):
            raise ValueError("project must be a Project instance.")
        next_revision = self._next_revision + 1
        entry = HistoryEntry(
            revision_id=next_revision,
            project=deepcopy(replace(project, revision_id=next_revision)),
            description=description,
        )
        self._entries = self._entries[: self._cursor + 1]
        self._entries.append(entry)
        self._cursor = len(self._entries) - 1
        self._next_revision = next_revision
        return deepcopy(entry)

    def undo(self) -> HistoryEntry:
        """Move one step backward in history and return the new current entry."""
        if not self.can_undo:
            raise ValueError("Nothing to undo.")
        self._cursor -= 1
        return self.current

    def redo(self) -> HistoryEntry:
        """Move one step forward in history and return the new current entry."""
        if not self.can_redo:
            raise ValueError("Nothing to redo.")
        self._cursor += 1
        return self.current

    def is_current_revision(self, revision_id: int) -> bool:
        """Return True iff revision_id matches the active history revision."""
        return self.revision_id == revision_id
