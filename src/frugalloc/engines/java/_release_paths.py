"""Portable font lookup; no font binaries are redistributed."""
import os
from pathlib import Path

def configured_fonts(bold=False):
    value=os.environ.get('FRUGALLOC_CODE_FONT_BOLD' if bold else 'FRUGALLOC_CODE_FONT')
    if not value:
        return []
    p=Path(value).expanduser()
    if not p.is_file():
        raise FileNotFoundError('Configured FrugalLoc code font does not exist')
    return [p]

def fallback_fonts(bold=False):
    return [Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSansMono-Bold.ttf' if bold else 'DejaVuSansMono.ttf'),
            Path('/usr/share/fonts/truetype/liberation2')/('LiberationMono-Bold.ttf' if bold else 'LiberationMono-Regular.ttf'),
            Path('/System/Library/Fonts/Menlo.ttc')]
