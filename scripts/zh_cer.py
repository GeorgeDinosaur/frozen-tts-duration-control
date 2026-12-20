"""Score UTF-8 JSONL reference/hypothesis pairs with the archived zh-cer-v1 rules."""
import argparse
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

from src.metrics import edits, tokens

def simplified_text(text, library, major):
    uchar = ctypes.c_uint16
    integer = ctypes.c_int32
    open_transform = getattr(library, f"utrans_openU_{major}")
    open_transform.argtypes = [
        ctypes.POINTER(uchar), integer, integer, ctypes.POINTER(uchar),
        integer, ctypes.c_void_p, ctypes.POINTER(integer),
    ]
    open_transform.restype = ctypes.c_void_p
    transform = getattr(library, f"utrans_transUChars_{major}")
    transform.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(uchar), ctypes.POINTER(integer), integer,
        integer, ctypes.POINTER(integer), ctypes.POINTER(integer),
    ]
    transform.restype = None
    close = getattr(library, f"utrans_close_{major}")
    close.argtypes = [ctypes.c_void_p]
    close.restype = None

    transform_name = "Traditional-Simplified".encode("utf-16-le")
    name_size = len(transform_name) // 2
    identifier = (uchar * name_size).from_buffer_copy(transform_name)
    error = integer(0)
    handle = open_transform(identifier, name_size, 0, None, 0, None, ctypes.byref(error))
    if not handle or error.value > 0:
        raise RuntimeError(f"Cannot open ICU transform, error {error.value}")
    try:
        raw = text.encode("utf-16-le")
        constraints = len(raw) // 2
        buffer = (uchar * max(64, constraints * 4 + 1))()
        ctypes.memmove(buffer, raw, len(raw))
        length = integer(constraints)
        limit = integer(constraints)
        error = integer(0)
        transform(handle, buffer, ctypes.byref(length), len(buffer), 0, ctypes.byref(limit), ctypes.byref(error))
        if error.value > 0 or not 0 <= length.value < len(buffer):
            raise RuntimeError(f"ICU transform failed, error {error.value}")
        return ctypes.string_at(buffer, length.value * 2).decode("utf-16-le")
    finally:
        close(handle)


DIGITS = "零一二三四五六七八九"
NUMBER = re.compile(r"(?<![A-Za-z0-9])[0-9]+(?:\.[0-9]+)?(?![A-Za-z0-9])")
PUNCT = frozenset(".,:/+-%")
ICU = 70


def cardinal(digits):
    if len(digits) == 1 or digits.startswith("0"):
        return "".join(DIGITS[int(d)] for d in digits)
    result = []
    zero = False
    for i, digit in enumerate(digits):
        value = int(digit)
        place = len(digits) - 1 - i
        if not value:
            zero = bool(result)
            continue
        if zero:
            result.append("零")
            zero = False
        if not (i == 0 and place == 1 and value == 1):
            result.append(DIGITS[value])
        result.append(("", "十", "百", "千")[place])
    return "".join(result)


def verbalize_numbers(text):
    def replace(match):
        start, end = match.span()
        before, after = text[:start], text[end:]
        if (before and before[-1] in "/:+-" or after and after[0] in "/:%"
                or any(len(part) > 1 and part[0] in PUNCT and part[1].isascii() and part[1].isdigit()
                       for part in (before[::-1], after))):
            return match[0]
        whole, dot, fraction = match[0].partition(".")
        if len(whole) > 4:
            return match[0]
        return cardinal(whole) + ("点" + "".join(DIGITS[int(d)] for d in fraction) if dot else "")
    return NUMBER.sub(replace, text)


@lru_cache(maxsize=4096)
def normalize(text, numeric=True):
    folded = unicodedata.normalize("NFKC", text).casefold()
    simplified = simplified_text(folded, ctypes.CDLL(f"libicui18n.so.{ICU}"), ICU)
    return "".join(tokens(verbalize_numbers(simplified) if numeric else simplified, "zh"))


def score(ref, hyp):
    a, b = normalize(ref), normalize(hyp)
    original = edits(ref, hyp, "zh")
    script = edits(normalize(ref, False), normalize(hyp, False), "zh")
    final = edits(a, b, "zh")
    return {"ref": ref, "hyp": hyp, "normalized_ref": a, "normalized_hyp": b,
            "old_errors": original[0], "old_units": original[1],
            "script_errors": script[0], "script_units": script[1],
            "errors": final[0], "units": final[1]}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcripts", type=Path)
    args = parser.parse_args()
    with args.transcripts.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                print(json.dumps(score(row["ref"], row["hyp"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
