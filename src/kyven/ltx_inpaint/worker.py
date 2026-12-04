"""Run the inpainting adapter inside Kyven's isolated LTX worker."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kyven.ltx_clean_plate.worker import run
from kyven.ltx_inpaint.guide import reference

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), reference=reference, task="Inpaint (Beta)")
