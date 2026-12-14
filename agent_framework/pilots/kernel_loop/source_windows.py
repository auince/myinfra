"""Literal source views for the adaptive optimizer. No file access or prompt text."""

MAX_LITERALS = 6
MAX_PER_FILE = 3
MAX_LITERAL_CHARS = 96
MAX_HITS = 2
RADIUS = 20
MAX_WINDOW_CHARS = 4000
MAX_CHARS = 24000

INVALID = "invalid source focus"
NO_MATCH = "no matching line in a focused file"
TOO_LARGE = "source windows too large"
OUTSIDE = "anchor outside latest source window"


def validate(paths, focus):
    """Validate before fetching. A focus cannot authorize any extra path."""
    if (
        type(paths) is not list
        or not 1 <= len(paths) <= 3
        or any(type(path) is not str for path in paths)
        or len(set(paths)) != len(paths)
        or type(focus) is not dict
        or not focus
        or not focus.keys() <= set(paths)
    ):
        raise ValueError(INVALID)
    count = 0
    for terms in focus.values():
        if type(terms) is not list or not 1 <= len(terms) <= MAX_PER_FILE:
            raise ValueError(INVALID)
        if any(
            type(term) is not str
            or len(term) > MAX_LITERAL_CHARS
            or not term.strip()
            or not term.isprintable()
            for term in terms
        ) or len(set(terms)) != len(terms):
            raise ValueError(INVALID)
        count += len(terms)
    if count > MAX_LITERALS:
        raise ValueError(INVALID)


def _centers(lines, terms):
    centers = set()
    unmatched = 0
    more = False
    for term in terms:
        found = 0
        for i, line in enumerate(lines):
            if term in line:
                if found == MAX_HITS:
                    more = True
                    break
                centers.add(i)
                found += 1
        unmatched += not found
    if not centers:
        raise ValueError(NO_MATCH)
    return sorted(centers), unmatched, more


def _view(lines, centers, unmatched, more, limit):
    windows = []
    previous = 0
    covered = 0
    for center in centers:
        if center < previous:
            continue
        # Preserve whole original lines, including indentation and CRLF. Never join
        # across an omitted line, even if a shorter neighboring line would fit.
        start, end = center, center + 1
        left = limit - len(lines[center])
        if left < 0:
            raise ValueError(TOO_LARGE)
        for _ in range(RADIUS):
            if start > previous and len(lines[start - 1]) <= left:
                start -= 1
                left -= len(lines[start])
            if end < len(lines) and len(lines[end]) <= left:
                left -= len(lines[end])
                end += 1
        windows.append(
            {"start_line": start + 1, "end_line": end, "text": "".join(lines[start:end])}
        )
        previous = end
        covered += end - start
    return {
        "line_count": len(lines),
        "truncated": covered < len(lines),
        "unmatched_literals": unmatched,
        "more_matching_lines": more,
        "windows": windows,
    }


def project(files, focus):
    """Share one character budget across focused windows and any requested full files."""
    validate(list(files), focus)
    left = MAX_CHARS
    details = {}
    for name, text in files.items():
        if name in focus:
            lines = text.splitlines(keepends=True)
            details[name] = (lines, *_centers(lines, focus[name]))
        else:
            left -= len(text)
    count = sum(len(info[1]) for info in details.values())
    limit = min(MAX_WINDOW_CHARS, left // count)
    return {
        name: _view(*details[name], limit) if name in details else text
        for name, text in files.items()
    }


def stats(view):
    sections = [part for v in view.values() if type(v) is dict for part in v["windows"]]
    full = sum(len(v) for v in view.values() if type(v) is str)
    return {"windows": len(sections), "visible_chars": full + sum(len(w["text"]) for w in sections)}


def visible(view, edits):
    """A single anchor must fit a single visible section. Full-file uniqueness is separate."""
    if type(view) is str:
        return True
    return (
        type(edits) is list
        and 1 <= len(edits) <= 64
        and all(
            type(edit) is dict
            and type(edit.get("old")) is str
            and any(edit["old"] in section["text"] for section in view["windows"])
            for edit in edits
        )
    )
