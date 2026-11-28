---
paths:
  - "**/*.py"
  - "**/*.pyi"
---

# Python Coding Style

## Standards

- Follow **PEP 8** conventions
- Use **type annotations** on all function signatures (`mypy` strict)

## Immutability

Prefer immutable data structures:

```python
from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class CalibrationConfig:
    temperature: float
    alpha: float


class SplitRatios(NamedTuple):
    train: float
    val: float
    test: float
```

## Formatting & Linting

- **`ruff check`** for linting, import sorting (`I`), pytest hygiene (`PT`), security (`S`), and NumPy (`NPY`)
- **`ruff format`** for code formatting (line length 120, Python 3.11 target)

## Reference

See `python-patterns.md` for comprehensive Python idioms and patterns.
