"""Safely add an opt-in raster dump to handnote/hanzi_font.py.

Run from the HandNote project root:
    python tools/enable_raster_dump.py

Then build with:
    Windows PowerShell:
      $env:HANDNOTE_DEBUG_CHAR = "清"
      $env:HANDNOTE_DEBUG_DIR = "debug_rasters"
      python -m handnote ...

Only the selected character is exported. Every captured set for that
character is saved immediately before _cell_glyph receives the same array.
"""
from __future__ import annotations

import re
from pathlib import Path

TARGET = Path("handnote/hanzi_font.py")

PATTERN = re.compile(
    r"(?P<indent>            )traced = _cell_glyph\("
    r"rasterize_strokes\(strokes, size, pressure=pressure\),\s*"
    r"(?P<indent2>                                 )upem, 128, cjk=True\)"
)

REPLACEMENT = """            raster = rasterize_strokes(strokes, size, pressure=pressure)
            if __import__("os").environ.get("HANDNOTE_DEBUG_CHAR") == ch:
                from PIL import Image

                debug_dir = Path(
                    __import__("os").environ.get("HANDNOTE_DEBUG_DIR", "debug_rasters")
                )
                debug_dir.mkdir(parents=True, exist_ok=True)
                debug_path = debug_dir / f"U+{ord(ch):04X}_set{set_no}.png"
                Image.fromarray(raster).save(debug_path)
                print(f"[HandNote raster debug] {debug_path}")
            traced = _cell_glyph(raster, upem, 128, cjk=True)"""

def main() -> int:
    if not TARGET.is_file():
        raise SystemExit(
            f"Cannot find {TARGET}. Run this script from the HandNote project root."
        )

    source = TARGET.read_text(encoding="utf-8")
    matches = list(PATTERN.finditer(source))

    if len(matches) == 0:
        if "HANDNOTE_DEBUG_CHAR" in source:
            raise SystemExit("Raster debug hook already appears to be installed; no file changed.")
        raise SystemExit(
            "The expected rasterize_strokes -> _cell_glyph code was not found. "
            "No file changed; this version of hanzi_font.py differs from the patch target."
        )
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one raster handoff, found {len(matches)}. No file changed."
        )

    updated = PATTERN.sub(REPLACEMENT, source, count=1)
    backup = TARGET.with_suffix(TARGET.suffix + ".before_raster_debug.bak")
    if backup.exists():
        raise SystemExit(
            f"Backup already exists at {backup}; no file changed. "
            "Keep the existing backup and inspect the current file before retrying."
        )

    backup.write_text(source, encoding="utf-8")
    TARGET.write_text(updated, encoding="utf-8")
    print(f"Patched: {TARGET}")
    print(f"Backup:  {backup}")
    print("Set HANDNOTE_DEBUG_CHAR to one character to export its raster PNG(s).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
