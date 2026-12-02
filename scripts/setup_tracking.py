"""Install the PyTorch tracking modules into Kyven's prepared core runtime."""
import subprocess
import sys


if __name__ == "__main__":
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run([*pip, "opencv-python-headless>=4.10,<5", "OpenEXR==3.4.14",
                    "dm-tree==0.1.10", "einops==0.8.2", "einshape==1.0"], check=True)
    # Upstream also declares its JAX training stack. The two inference backends use PyTorch.
    subprocess.run([*pip, "--no-deps", "https://github.com/google-deepmind/tapnet/archive/"
                    "c2cbab81cc06092b5f05bfe2da7bfec54e2079c9.zip"], check=True)
