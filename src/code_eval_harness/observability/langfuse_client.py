from __future__ import annotations
import os
from functools import wraps
from code_eval_harness.config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

_langfuse = None


def _get_langfuse():
    global _langfuse
    if _langfuse is None and LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
        try:
            from langfuse import Langfuse
            _langfuse = Langfuse(
                public_key=LANGFUSE_PUBLIC_KEY,
                secret_key=LANGFUSE_SECRET_KEY,
                host=LANGFUSE_HOST,
            )
        except Exception:
            pass
    return _langfuse


def observe(name: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            lf = _get_langfuse()
            if lf is None:
                return fn(*args, **kwargs)
            trace = lf.trace(name=name)
            span = trace.span(name=name)
            try:
                result = fn(*args, **kwargs)
                span.end(output=str(result)[:500] if result else None)
                return result
            except Exception as e:
                span.end(level="ERROR", status_message=str(e))
                raise
        return wrapper
    return decorator
