"""Small PEP 440 helpers for the release forms SneppX-ALG publishes.

Supports ``N(.N)*`` with optional ``aN``, ``bN``, ``rcN``, ``.postN`` and
``.devN`` segments, which covers every version the project releases.
"""

import re

_PATTERN = re.compile(
    r"^\s*v?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_l>a|b|rc|alpha|beta|c|pre|preview)[-_.]?(?P<pre_n>\d*))?"
    r"(?:[-_.]?(?:post|rev|r)[-_.]?(?P<post>\d*))?"
    r"(?:[-_.]?dev[-_.]?(?P<dev>\d*))?\s*$",
    re.IGNORECASE,
)
_PRE_RANK = {
    "a": 0,
    "alpha": 0,
    "b": 1,
    "beta": 1,
    "c": 2,
    "rc": 2,
    "pre": 2,
    "preview": 2,
}


class InvalidVersion(ValueError):
    pass


def parse(text):
    """Return a sortable key for ``text``; raise InvalidVersion if unsupported."""
    match = _PATTERN.match(str(text))
    if not match:
        raise InvalidVersion(f"unsupported version: {text!r}")
    release = [int(p) for p in match.group("release").split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    inf = float("inf")
    pre = (inf, 0)
    if match.group("pre_l"):
        pre = (_PRE_RANK[match.group("pre_l").lower()], int(match.group("pre_n") or 0))
    post = -1
    if match.group("post") is not None:
        post = int(match.group("post") or 0)
    dev = (inf, 0)
    if match.group("dev") is not None:
        dev = (0, int(match.group("dev") or 0))
    has_pre = bool(match.group("pre_l"))
    if match.group("dev") is not None and not has_pre and post < 0:
        pre = (-1, 0)
    return (tuple(release), pre, post, dev)


def is_prerelease(text):
    match = _PATTERN.match(str(text))
    if not match:
        raise InvalidVersion(f"unsupported version: {text!r}")
    return bool(match.group("pre_l") or match.group("dev") is not None)


def compare(a, b):
    ka, kb = parse(a), parse(b)
    return (ka > kb) - (ka < kb)
