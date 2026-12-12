"""Reading the text of a model file (ETABS / SAP2000 / SAFE text files, 2026-12-11).

One decoding for the whole import - the check of the file's kind and the reading of its
tables see the same text:

* a byte-order mark says the encoding: UTF-8, UTF-16 little- or big-endian;
* no mark: UTF-8 when the bytes are valid UTF-8 (plain ASCII files are);
* else a file of an older program in the code page of the computer that wrote it.  The bytes
  do not say which: the encoding asked for (``encoding``), else this computer's own code page
  (Thai Windows: cp874), else Western (cp1252), else Latin-1 - each byte one character, so
  names that differ in the file still differ in the model.  The import says which was taken.

Never a replacement character in place of a letter: two names would become one."""
from __future__ import annotations

import codecs
import locale
from typing import Optional, Tuple

_BOMS = ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))


def decode_bytes(raw: bytes, encoding: Optional[str] = None) -> Tuple[str, str, str]:
    """(text, the encoding it was read in, a note for the import report - "" when the file
    says its encoding or is UTF-8)."""
    if encoding:
        return raw.decode(encoding).lstrip("﻿"), encoding, ""
    for bom, enc in _BOMS:
        if raw.startswith(bom):
            return raw.decode(enc).lstrip("﻿"), enc, ""
    try:
        return raw.decode("utf-8"), "utf-8", ""
    except UnicodeDecodeError:
        pass
    tried = []
    own = (locale.getpreferredencoding(False) or "").lower().replace("_", "-")
    for enc in (own, "cp1252", "latin-1"):
        if not enc or enc in tried or enc.replace("-", "") in ("utf8", "utf8sig", "ascii", "ansix3.41968"):
            continue
        tried.append(enc)
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        return text, enc, (f"The file is not UTF-8 and does not say its encoding: read as {enc} - names with "
                           "letters of another language may read wrongly (they stay distinct)")
    return raw.decode("latin-1"), "latin-1", "The file's encoding is not known: read as latin-1"


def read_text(path: str, encoding: Optional[str] = None) -> Tuple[str, str, str]:
    """:func:`decode_bytes` of a file."""
    with open(path, "rb") as fh:
        return decode_bytes(fh.read(), encoding)


def decode_start(raw: bytes) -> str:
    """The text of the START of a file (a piece read to recognise it): decoded as
    :func:`decode_bytes` reads the whole file, but a character cut by the end of the piece
    (a Thai letter of three bytes across the 64 KiB mark, half a UTF-16 pair) is simply
    left out - never a failure of a sound file."""
    import codecs
    for bom, enc in ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16")):
        if raw.startswith(bom):
            return codecs.getincrementaldecoder(enc)(errors="strict").decode(raw, final=False)
    try:
        return codecs.getincrementaldecoder("utf-8")(errors="strict").decode(raw, final=False)
    except UnicodeDecodeError:
        return decode_bytes(raw)[0]  # (a legacy code page: one byte a character, nothing to cut)


# ------------------------------------------------------------------ the code page, chosen (I02)
# the code pages of the Windows programs that wrote such files, most likely here first
CODE_PAGES = (("cp874", "Thai"), ("cp1252", "Western European"), ("cp1250", "Central European"),
              ("cp1251", "Cyrillic"), ("cp1253", "Greek"), ("cp1258", "Vietnamese"), ("cp932", "Japanese"),
              ("cp936", "Chinese (Simplified)"), ("cp949", "Korean"), ("cp950", "Chinese (Traditional)"))


def needs_choice(raw: bytes) -> bool:
    """The bytes do not say how they are to be read: no byte-order mark, not UTF-8 (so: letters
    of a code page).  What the names of such a file are depends on the code page taken - the
    computer that reads it cannot know which one wrote it (2026-12-12, I02: the same file gave
    other joint names on another computer, and Save kept them)."""
    for bom, _enc in _BOMS:
        if raw.startswith(bom):
            return False
    try:
        raw.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def guessed(raw: bytes) -> str:
    """The code page :func:`decode_bytes` takes when none is given."""
    return decode_bytes(raw)[1]


def previews(raw: bytes, limit: int = 6) -> list:
    """[(encoding, its name, [the first names of the file with letters beyond ASCII, as that
    code page reads them])] for the code pages that can read the file - to choose by eye."""
    import re
    out = []
    for enc, label in CODE_PAGES:
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        seen = []
        for tok in re.findall(r"[^\s=\"',;()]*[^\x00-\x7f][^\s=\"',;()]*", text):
            if tok not in seen:
                seen.append(tok)
                if len(seen) >= limit:
                    break
        out.append((enc, label, seen))
    return out
