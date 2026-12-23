"""Progress bar for the simulation runners.

``tqdm`` belongs to the optional ``[dev]`` extra; without it the runners still
work and simply report no progress.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator, Optional

try:
    from tqdm import tqdm
except ImportError:

    class tqdm:  # type: ignore[no-redef]
        """Silent stand-in: iterates over ``iterable`` and ignores progress updates."""

        def __init__(self, iterable: Optional[Iterable[Any]] = None, **kwargs: Any) -> None:
            self.iterable = iterable

        def __iter__(self) -> Iterator[Any]:
            return iter(self.iterable or ())

        def set_postfix_str(self, *args: Any, **kwargs: Any) -> None:
            pass


__all__ = ["tqdm"]
