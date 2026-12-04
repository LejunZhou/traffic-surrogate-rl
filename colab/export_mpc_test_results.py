"""Export MPC evaluation evidence, omitting regenerable SUMO network files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile


def export_results(out: Path, destination: Path) -> dict:
    out, destination = out.resolve(), destination.resolve()
    if not (out / "manifest.json").is_file():
        raise FileNotFoundError(f"Evaluation manifest missing: {out}")
    if destination == out or out in destination.parents:
        raise ValueError("Write the export outside the evaluation directory")
    allowed_suffixes = {".json", ".jsonl", ".log", ".md", ".npz", ".py", ".yaml"}
    candidates = []
    for directory, directories, names in os.walk(out, followlinks=False):
        directories[:] = sorted(name for name in directories
                                 if name not in {"network", "networks", "__pycache__"}
                                 and not (Path(directory) / name).is_symlink())
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix in allowed_suffixes and not path.is_symlink():
                candidates.append(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=3, allowZip64=True) as archive:
        for path in candidates:
            # JSON status files are atomically replaced by the evaluator. Read
            # each file once so that its exported hash matches its stored bytes.
            data = path.read_bytes()
            relative = path.relative_to(out).as_posix()
            hashes[relative] = hashlib.sha256(data).hexdigest()
            archive.writestr(out.name + "/" + relative, data)
        evidence = dict(schema=1, source_directory=out.name, files=hashes,
                        omitted="Regenerable SUMO network directories, process locks, symlinks, and temporary files.",
                        snapshot="Files captured individually; running status/log snapshots may have different update times.")
        archive.writestr(out.name + "/export_manifest.json", json.dumps(evidence, indent=2) + "\n")
    temporary.replace(destination)
    result = dict(path=str(destination), files=len(hashes), bytes=destination.stat().st_size,
                  sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zip", dest="destination", type=Path, required=True)
    args = parser.parse_args()
    export_results(args.out, args.destination)


if __name__ == "__main__":
    main()
