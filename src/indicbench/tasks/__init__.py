"""Task registry. Importing this package registers every built-in task."""

from .base import TASKS, Puzzle, Task, get_task
from . import automata, graph, slt, tournament  # noqa: F401  (registration)

__all__ = ["TASKS", "Puzzle", "Task", "get_task"]
