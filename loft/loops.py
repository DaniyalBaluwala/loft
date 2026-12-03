"""Stop a model that is stuck repeating itself (common with small models and greedy decoding)."""
import re


def cut_loop(text, min_period=16, max_period=400, repeats=3):
    """If the text ends in the same passage repeated `repeats` times (a small model stuck in a loop),
    return it cut after the first copy; else None."""
    n = len(text)
    for p in range(min_period, min(max_period, n // repeats) + 1):
        tail = text[n - p:]
        if text[n - repeats * p:] == tail * repeats and len(set(tail.strip())) >= 5:  # not "=====" or "- - -"
            return text[:n - (repeats - 1) * p]
    return None


def repeated_line(text, repeats=4, window=12, min_len=16):
    """The same (non-trivial) line 4 times within the last 12 lines: cut before its 2nd copy.
    Short lines (`break;`, `}`, `---`) never count, so normal code and tables are left alone."""
    lines = text.split("\n")
    keys = [re.sub(r"\W+", "", l.lower()) for l in lines]
    last = len(lines) - 2 if len(lines) > 1 and not keys[-1] else len(lines) - 1  # the line just completed
    if last < 0 or len(keys[last]) < min_len:
        return None
    seen = [i for i in range(max(0, last - window + 1), last + 1) if keys[i] == keys[last]]
    if len(seen) >= repeats:
        return "\n".join(lines[:seen[1]]).rstrip()
    return None


def stop_loop(text):
    """The text cut after the first copy of a repeated passage, or None if it isn't looping."""
    return repeated_line(text) or cut_loop(text)
