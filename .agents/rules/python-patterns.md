---
paths:
  - "**/*.py"
  - "**/*.pyi"
---

# Python Patterns

## Protocol (Duck Typing)

```python
from typing import Protocol


class Scorer(Protocol):
    def score(self, payload: dict[str, object]) -> dict[str, object]: ...
```

## Dataclasses as DTOs

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitSpec:
    train_end: str
    cal_end: str
    embargo_hours: int = 24
```

## Context Managers & Generators

- Use context managers (`with` statement) for file and resource management
- Use generators (`Iterator[...]`) for streaming JSONL datasets safely
