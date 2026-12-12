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
