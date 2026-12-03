"""Rebuild Kyven's Windows x64 HQ-SAM 2 wheel in an x64 Visual Studio developer shell."""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REVISION = "e696978d60352dc9a26b12631cd91781502c6546"
ARCHIVE_SHA256 = "77d1be7fc93cf7c0e3966a2d27f16393bbcfd4f302ac2914ddb089386fb579f5"
SOURCE = Path(__file__).resolve().parent


def build(archive: Path, work: Path, output: Path, cuda: Path) -> None:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("HQ-SAM 2 archive checksum mismatch")
    prefix = f"sam-hq-{REVISION}/sam-hq2/"
    with zipfile.ZipFile(archive) as upstream:
        for item in upstream.namelist():
            relative = item.removeprefix(prefix)
            if not item.startswith(prefix) or item.endswith("/"):
                continue
            if relative.startswith("sam2/") or relative in {"setup.py", "README.md", "pyproject.toml"}:
                target = work / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(upstream.read(item))
        (work / "LICENSE").write_bytes(upstream.read(f"sam-hq-{REVISION}/LICENSE"))
    shutil.copyfile(SOURCE / "LICENSE_cctorch", work / "LICENSE_cctorch")
    shutil.copyfile(cuda / "EULA.txt", work / "LICENSE_CUDA")
    (work / "NOTICE").write_text(
        "Kyven packages HQ-SAM 2 at " + REVISION + " with a modified native binding "
        "and PyTorch SDPA dispatch in the mask decoder and memory attention. "
        "CUDA labeling kernels are from Meta SAM 2 and Connected_components_PyTorch. "
        "The CPU path uses OpenCV. The binary links the NVIDIA CUDA runtime. "
        "See LICENSE, LICENSE_cctorch and LICENSE_CUDA.\n", encoding="utf-8")
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index",
                    str(SOURCE / "pytorch-sdpa.patch")], cwd=work, check=True)
    original = (work / "sam2/csrc/connected_components.cu").read_text(encoding="utf-8")
    start = original.index("#define BLOCK_ROWS")
    end = original.index("} // namespace cc2d") + len("} // namespace cc2d")
    (work / "kernels.cuh").write_text(original[:original.index("#include")] + original[start:end],
                                       encoding="utf-8")
    shutil.copyfile(SOURCE / "_C.pyx", work / "sam2/_C.pyx")
    shutil.copyfile(SOURCE / "launch.h", work / "launch.h")
    obj = work / "launch.obj"
    subprocess.run([str(cuda / "bin/nvcc.exe"), "-O3", "-c", str(SOURCE / "launch.cu"),
                    "-I", str(work), "-Xcompiler=/MD", "-gencode=arch=compute_70,code=compute_70",
                    "-gencode=arch=compute_89,code=sm_89", "-o", str(obj)], check=True)
    # Keep upstream package discovery, metadata and dependencies. Replace its
    # Python-version-specific PyTorch binding with one CPython stable-ABI extension.
    config = (work / "setup.py").read_text(encoding="utf-8")
    metadata = config[:config.index("# By default, we also build")]
    setup = config[config.index("# Setup configuration"):]
    extension = (
        "from Cython.Build import cythonize\nfrom setuptools import Extension\n"
        "extension = Extension('sam2._C', ['sam2/_C.pyx'], include_dirs=['.'], "
        f"extra_objects=[{str(obj)!r}], library_dirs=[{str(cuda / 'lib/x64')!r}], "
        "libraries=['cudart_static'], py_limited_api=True, "
        "define_macros=[('Py_LIMITED_API', '0x030a0000')])\n"
    )
    setup = setup.replace("version=VERSION,", 'version=VERSION + "+kyven.2",')
    setup = setup.replace("ext_modules=get_extensions(),",
                          "ext_modules=cythonize([extension], language_level=3),")
    setup = setup.replace("cmdclass=cmdclass,",
                          "license_files=['LICENSE', 'LICENSE_cctorch', 'LICENSE_CUDA', 'NOTICE'],")
    (work / "setup.py").write_text(metadata + extension + setup, encoding="utf-8")
    subprocess.run([sys.executable, "setup.py", "bdist_wheel", "--py-limited-api", "cp310",
                    "--dist-dir", str(output)], cwd=work, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local copy of the pinned upstream ZIP")
    parser.add_argument("--output", type=Path, default=SOURCE.parents[1] / "requirements/wheels")
    args = parser.parse_args()
    if sys.platform != "win32" or not shutil.which("cl.exe") or not os.environ.get("CUDA_PATH"):
        parser.error("Use an x64 Visual Studio developer shell with CUDA_PATH set to the toolkit.")
    with tempfile.TemporaryDirectory(prefix="kyven-sam2-wheel-") as directory:
        work = Path(directory)
        archive = args.archive or work / "upstream.zip"
        if args.archive is None:
            urllib.request.urlretrieve(f"https://codeload.github.com/SysCV/sam-hq/zip/{REVISION}", archive)
        build(archive, work, args.output.resolve(), Path(os.environ["CUDA_PATH"]))


if __name__ == "__main__":
    main()
