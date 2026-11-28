---
name: error-handling
description: Patterns for robust fail-closed error handling in Python ML pipelines. Covers typed exceptions, boundary validation, explicit failure propagation, and zero silent fallbacks.
---

# Error Handling Patterns (Python ML)

## Core Principles

1. **Fail fast and loudly** — validate schemas, types, NaN/Inf, and probability sums at module boundaries.
2. **Typed errors over bare exceptions** — define explicit domain exceptions (`DatasetError`, `ConfigError`, `ModelNotLoadedError`).
3. **Never swallow errors silently** — ban `except: pass`, `except Exception: pass`, and `fillna(0)` on financial/probability fields.
4. **Preserve tracebacks** — always chain exceptions (`raise DomainError(...) from exc`).

## Canonical Python Pattern

```python
class ContractViolationError(ValueError):
    """Raised when an input/output payload violates ODL wire or probability invariants."""


def validate_probs(probs: dict[str, float], tolerance: float = 1e-6) -> None:
    required = ("VERIFIED", "NEED_INFO", "REJECTED")
    if set(probs) != set(required):
        raise ContractViolationError(f"Expected keys {required}, got {tuple(probs)}")
    total = sum(float(probs[k]) for k in required)
    if abs(total - 1.0) > tolerance:
        raise ContractViolationError(f"Probabilities must sum to 1.0 ± {tolerance}, got {total}")
```

## Checklist

- [ ] Zero bare `except:` or `except Exception: pass`
- [ ] Zero `fillna(0)` masking missing amounts, liters, or probabilities
- [ ] Every external schema/file boundary validates inputs fail-closed
- [ ] File handles use `with` context managers
