"""Start the private Comfy backend with the selected CUDA interpreter."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    home = Path(sys.argv.pop(1))
    comfy = home / "ComfyUI"
    sys.path[:0] = [str(comfy), str(home / "api-deps")]
    runpy.run_path(str(comfy / "main.py"), run_name="__main__")
