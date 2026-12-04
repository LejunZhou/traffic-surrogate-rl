"""Package the standalone M14 source and a Colab notebook (default: the CTM one) for upload to Colab.

No datasets, results, credentials, environment directories, or Git metadata are
included. The notebook reuses round-0 data already stored on Google Drive.
GRU-direct: --notebook colab/m14_gru_direct.ipynb --out runs/gru_direct_delivery/m14_gru_direct_colab.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def build(destination, notebook="colab/m14_ctm_ppo.ipynb"):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for directory in ("src", "scripts", "configs", "tests", "docs"):
        for path in sorted((ROOT / "m14" / directory).rglob("*")):
            if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".log"):
                paths.append(path)
    paths += [ROOT / "m14" / name for name in ("README.md", "run.py", "pyproject.toml")]
    paths.append(ROOT / notebook)
    inventory = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for p in paths:
            archive.write(p, p.relative_to(ROOT))
        archive.writestr("m14/BUNDLE_MANIFEST.json" if "ctm" not in notebook else "m14/CTM_BUNDLE_MANIFEST.json",
                         json.dumps({"files": inventory}, indent=2))
    with ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Source archive integrity check failed")
    print(f"{destination}\n{len(paths)} source files; {destination.stat().st_size:,} bytes")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "runs/ctm_delivery/m14_ctm_colab.zip"))
    parser.add_argument("--notebook", default="colab/m14_ctm_ppo.ipynb", help="notebook path relative to the repository")
    args = parser.parse_args()
    build(args.out, args.notebook)
