"""Input bounds, and the errors raised when they are crossed.

Untrusted text reaches every entry point, and the work grows with its size:
feature hashing is a pure-Python loop that holds the GIL, encoder
self-attention is quadratic, and beam search re-gathers the cross-attention
cache once per token. One large request slows the whole process. Each bound has
an environment variable, and crossing one raises: truncating would return a
plausible answer computed from part of the input.
"""

from __future__ import annotations

import os
import re
from typing import Sequence

__all__ = [
    "InputTooLongError",
    "EmptyInputError",
    "DecodeError",
    "OutputTruncatedError",
    "CorruptModelFileError",
    "MAX_DETECT_CHARS",
    "MAX_LINE_TOKENS",
    "MAX_ENCODER_TOKENS",
    "MAX_NUM_BEAMS",
    "MAX_LENGTH_PENALTY",
    "DEFAULT_MAX_MODEL_MB",
    "MAX_MODEL_MB",
    "has_visible_content",
    "check_length",
]


class InputTooLongError(ValueError):
    """Input crossed a configured size bound."""


class EmptyInputError(ValueError):
    """Input has no visible content, so there is nothing to work on."""


class DecodeError(RuntimeError):
    """Generation produced no usable sequence."""


class OutputTruncatedError(DecodeError):
    """Generation hit ``max_new_tokens`` before the model finished.

    ``tokens`` holds the ids generated up to the cap.
    """

    def __init__(self, message: str, tokens: Sequence[int] = ()) -> None:
        super().__init__(message)
        self.tokens = list(tokens)


class CorruptModelFileError(ValueError):
    """A downloaded side file does not match the model it belongs to."""


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _env_optional_int(name: str) -> "int | None":
    """An integer bound that is ``None`` when the variable is unset."""
    if os.environ.get(name) is None:
        return None
    return _env_int(name, 0)


#: Characters accepted by :class:`~linguonnx.detect.LanguageDetector`.
#: Accuracy saturates after a few hundred, so this only keeps the hashing loop short.
MAX_DETECT_CHARS = _env_int("LINGUONNX_MAX_DETECT_CHARS", 10_000)

#: Tokens read from one line of text before the featurizer stops.
#:
#: The value is fastText's ``Dictionary::MAX_LINE_SIZE``. In fastText 0.9.2 only
#: the unsupervised ``getLine`` applies it, and these supervised LID models do
#: not, so this is linguonnx's own bound and not a parity fix.
MAX_LINE_TOKENS = _env_int("LINGUONNX_MAX_LINE_TOKENS", 1024)

#: Tokens accepted by the translation encoder: the largest positional table of
#: a registered architecture (M2M100; Marian has 512).
MAX_ENCODER_TOKENS = _env_int("LINGUONNX_MAX_ENCODER_TOKENS", 1024)

#: Beams accepted by beam search. Cost is linear in it; quality stops
#: improving well below 32.
MAX_NUM_BEAMS = _env_int("LINGUONNX_MAX_NUM_BEAMS", 32)

#: Largest single model, in MB, that routing may put on a route. ``None`` is
#: no bound. This is a routing bound, not an input bound: the router serves
#: the pair with a chain of smaller models. See ``docs/routing.md``.
MAX_MODEL_MB = _env_optional_int("LINGUONNX_MAX_MODEL_MB")

#: The cap when nobody set one. MADLAD is over it and serves only pairs that
#: nothing smaller covers, through the oversize fallback.
DEFAULT_MAX_MODEL_MB = 2048


def operator_budget_is_set() -> bool:
    """Whether an operator, not the library default, set a size budget.

    Only the library default may be waived by a caller who names a model by
    hand. Reads the environment on every call, because :data:`MAX_MODEL_MB`
    froze at import.
    """
    return any(os.environ.get(name) is not None for name in
               ("LINGUONNX_MAX_MODEL_MB", "LINGUONNX_MAX_DOWNLOAD_MB")) \
        or MAX_MODEL_MB is not None

#: Upper bound on ``length_penalty``; beyond it the length term dominates the score.
MAX_LENGTH_PENALTY = 10.0


# Zero-width and bidi format characters, which ``str.strip()`` keeps.
_INVISIBLE = re.compile(r"[​-‏ -‮⁠-⁤﻿]")


def has_visible_content(text: str) -> bool:
    """True if ``text`` holds anything a reader would see."""
    return bool(_INVISIBLE.sub("", text).strip())


def check_length(size: int, limit: int, unit: str, knob: str) -> None:
    """Raise :class:`InputTooLongError` if ``size`` is over ``limit``."""
    if size > limit:
        raise InputTooLongError(
            f"input is {size} {unit}, over the limit of {limit}; "
            f"split the input or raise {knob}")
