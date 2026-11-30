"""Wonder AI Backend application loader.

The implementation is split into ordered chunks under ``backend/main_parts``.
Each chunk is executed in this module namespace so existing globals, route
decorators, startup handlers, and public API behavior stay unchanged while the
source files remain small enough to maintain.
"""
import sys
from pathlib import Path

# A log line must never fail a customer's check: on a console that can't encode some character
# (Windows cp1252 and Playwright's boxed error text, 1 Dec) the character is replaced, not raised.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

_CHUNK_DIR = Path(__file__).with_name("main_parts")
_CHUNK_FILES = [
    "part_01.py",
    "part_02.py",
    "part_03.py",
    "part_04.py",
    "part_05.py",
    "part_06.py",
    "part_07.py",
    "part_08.py",
    "part_09.py",
    "part_10.py",
    "part_11.py",
    "part_12.py",
    "part_13.py",
]

for _chunk_file in _CHUNK_FILES:
    _chunk_path = _CHUNK_DIR / _chunk_file
    exec(compile(_chunk_path.read_text(encoding="utf-8"), str(_chunk_path), "exec"), globals())
