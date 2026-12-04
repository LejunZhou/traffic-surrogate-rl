"""Build the portable, allowlisted full MPC test evaluation bundle and notebook."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]
COLAB = ROOT / "colab"
SOURCE = ROOT / "m14/runs/study/mpc_projected_adam_test_20261009/manifest.json"
LAUNCHER = ROOT / "m14/scripts/mpc_diag/run_sharded_test_comparison.py"
RUN_RELATIVE = "m14/runs/study/mpc_projected_adam_colab_v6e_20261009"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell(kind, value, index):
    item = dict(cell_type=kind, id=f"mpc-test-{index}", metadata={},
                source=textwrap.dedent(value).strip() + "\n")
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    return item


def build():
    assert LAUNCHER.is_file(), f"Sharded launcher not yet ready: {LAUNCHER}"
    source = json.loads(SOURCE.read_text())
    fingerprint_body = {key: value for key, value in source.items() if key != "fingerprint"}
    assert source["fingerprint"] == hashlib.sha256(json.dumps(fingerprint_body, sort_keys=True,
                                                   separators=(",", ":")).encode()).hexdigest()
    assert len(source["jobs"]) == 756
    files = sorted((ROOT / "m14/src").rglob("*.py"))
    files += sorted((ROOT / "m14/configs").rglob("*.yaml"))
    files += [ROOT / f"m14/configs/profiles/{split}.json" for split in ("val", "test", "ood")]
    files += [ROOT / "m14/scripts/mpc_diag" / name for name in (
        "diag_mpc.py", "comparison_mpc.py", "run_comparison.py", "run_test_comparison.py",
        "summarize_test_comparison.py", "run_sharded_test_comparison.py")]
    checkpoints = []
    for seed, selected_round in ((0, 5), (1, 5), (2, 4)):
        marker = ROOT / f"m14/runs/study/mpc_three_seed_20260925/eval/mpc_s{seed}_test.request.json"
        cfg = json.loads(marker.read_text())["request"]["environment"]
        ensemble = ROOT / "m14" / cfg["ensemble_dir"].split("/m14/", 1)[1]
        assert ensemble.name == f"ensemble_r{selected_round}"
        members = sorted(ensemble.glob("member_*/best.pt"))
        assert len(members) == 5
        files += [marker, ensemble / "manifest.json", *members]
        checkpoints.append(dict(seed=seed, round=selected_round,
                                directory=ensemble.relative_to(ROOT).as_posix(), members=len(members)))
    source_copy = COLAB / "mpc_source_test_manifest.json"
    source_copy.write_bytes(SOURCE.read_bytes())
    files += [source_copy, COLAB / "export_mpc_test_results.py"]
    files = sorted(set(files))
    for path in files:
        assert path.is_file() and not path.is_symlink(), path
        assert path.suffix in {".py", ".yaml", ".json", ".pt"}, path
    hashes = {path.relative_to(ROOT).as_posix(): sha(path) for path in files}
    for relative, expected in source["hashes"].items():
        assert relative in hashes, f"Frozen dependency missing from bundle: {relative}"
        assert hashes[relative] == expected, f"Frozen dependency changed: {relative}"
    memory_file = io.BytesIO()
    with tarfile.open(fileobj=memory_file, mode="w") as archive:
        for path in files:
            data = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            archive.addfile(info, io.BytesIO(data))
        data = (json.dumps(hashes, indent=2) + "\n").encode()
        info = tarfile.TarInfo("colab/mpc_test_bundle_manifest.json")
        info.size, info.mode, info.mtime = len(data), 0o644, 0
        archive.addfile(info, io.BytesIO(data))
    packed = gzip.compress(memory_file.getvalue(), compresslevel=6, mtime=0)
    bundle = COLAB / "m14_mpc_test_bundle.tar.gz"
    bundle.write_bytes(packed)
    bundle_sha = sha(bundle)
    (COLAB / "mpc_test_bundle_manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")

    cells = [cell("markdown", '''
        # Full remaining-horizon Projected Adam MPC evaluation

        **756 SUMO episodes:** free actions and six control blocks, each using three fixed
        surrogate ensembles and the same 90 ID / 36 OOD episodes per ensemble.
        Terminal cost is zero; at every 30-second decision the horizon covers the rest of
        the episode. The original one-second soft optimization budget and all controller
        source files are preserved. This is a separate cloud repeat with its own fingerprint;
        do not pool it with the local run because CPU speed/load can change Adam update counts.

        Select the desired Colab runtime (for example v6e-1 TPU for its host CPU), upload
        `m14_mpc_test_bundle.tar.gz` using the **Files sidebar**, then choose **Run all**.
        The unchanged solver runs on CPU; it does not use the TPU/GPU accelerator.
        Twelve workers use one Torch/BLAS thread each. Check the printed host inventory
        before launch; runtime availability varies. Existing Torch is preserved.

        Runtime files survive a browser disconnect but not runtime deletion or expiry.
        The final cell downloads an evidence ZIP. To export a partial run, interrupt the
        foreground evaluation and run the last cell; completed episodes can be resumed
        while this runtime remains available. The output includes all result metrics,
        rollouts, optimizer traces, manifests, status files and logs, excluding regenerable
        SUMO network directories.
        ''', 0), cell("code", '''
        import importlib.util, importlib.metadata, os, platform, subprocess, sys
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
            os.environ[name] = '1'
        packages = []
        for module, package in [('numpy','numpy'),('scipy','scipy'),('torch','torch'),
                                ('yaml','PyYAML'),('gymnasium','gymnasium')]:
            if importlib.util.find_spec(module) is None:
                packages.append(package)
        for package in ('eclipse-sumo','traci','sumolib'):
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = None
            if version != '1.27.1':
                packages.append(package + '==1.27.1')
        if packages:
            print('Installing:', packages, flush=True)
            subprocess.check_call([sys.executable,'-m','pip','install','-q',*packages])
        print('Python:', sys.version)
        print('Platform:', platform.platform(), '/ logical CPUs:', os.cpu_count())
        print('Versions:', {p:importlib.metadata.version(p) for p in
                            ('torch','numpy','scipy','gymnasium','eclipse-sumo','traci')})
        cpu_lines = subprocess.check_output(['lscpu'],text=True).splitlines()
        for line in cpu_lines:
            if line.startswith(('Model name:', 'CPU(s):', 'Thread(s) per core:',
                                'Core(s) per socket:', 'Socket(s):')):
                print(line)
        print(subprocess.check_output(['sumo','--version'],text=True).splitlines()[0])
        ''', 1), cell("code", f'''
        import gzip, hashlib, io, json, tarfile
        from pathlib import Path
        ROOT = Path('/content/traffic-surrogate-rl-fulltest')
        ROOT.mkdir(parents=True,exist_ok=True)
        bundle = Path('/content/m14_mpc_test_bundle.tar.gz')
        assert bundle.is_file(), 'Upload m14_mpc_test_bundle.tar.gz using the Files sidebar first.'
        packed = bundle.read_bytes()
        assert hashlib.sha256(packed).hexdigest() == {bundle_sha!r}, 'Bundle SHA256 mismatch'
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(packed)),mode='r:') as archive:
            for member in archive.getmembers():
                target = (ROOT/member.name).resolve()
                assert ROOT.resolve() in target.parents and member.isfile(), member.name
            archive.extractall(ROOT)
        bundled_hashes = json.loads((ROOT/'colab/mpc_test_bundle_manifest.json').read_text())
        for name, expected in bundled_hashes.items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
        print('Verified', len(bundled_hashes), 'files and all frozen local protocol dependencies.')
        del packed
        RUN = ROOT/{RUN_RELATIVE!r}
        LAUNCHER = ROOT/'m14/scripts/mpc_diag/run_sharded_test_comparison.py'
        ''', 2), cell("code", '''
        # Verify frozen inputs and prepare an independent cloud manifest/shard plan.
        # Fresh objective/feasibility preflight checks use development profile 17 only.
        prepared = subprocess.run([sys.executable,'-u',str(LAUNCHER),'prepare','--out',str(RUN),
                                   '--source-manifest',str(ROOT/'colab/mpc_source_test_manifest.json'),
                                   '--workers','12'],cwd=ROOT,text=True,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        print(prepared.stdout,flush=True)
        prepared.check_returncode()
        ''', 3), cell("code", '''
        # Stream child output explicitly: inherited stdout can be hidden by Colab.
        import signal
        with (RUN/'notebook_supervisor.log').open('a',buffering=1) as supervisor_log:
            process = subprocess.Popen([sys.executable,'-u',str(LAUNCHER),'run','--out',str(RUN)],
                                       cwd=ROOT,text=True,bufsize=1,
                                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            try:
                for line in process.stdout:
                    print(line,end='',flush=True)
                    supervisor_log.write(line)
            except KeyboardInterrupt:
                print('Stopping the supervisor and its workers; completed episodes are retained.',flush=True)
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                process.wait(timeout=30)
                raise
            return_code = process.wait()
            if return_code:
                raise subprocess.CalledProcessError(return_code,process.args)
        ''', 4), cell("code", '''
        # Also usable after interrupting the evaluation, to export partial evidence.
        subprocess.run([sys.executable,str(ROOT/'m14/scripts/mpc_diag/summarize_test_comparison.py'),
                        '--out',str(RUN)],check=True,cwd=ROOT)
        print((RUN/'summary.md').read_text())
        archive = Path('/content')/(RUN.name+'_results.zip')
        exported = subprocess.run([sys.executable,str(ROOT/'colab/export_mpc_test_results.py'),
                                   '--out',str(RUN),'--zip',str(archive)],cwd=ROOT,text=True,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        print(exported.stdout,flush=True)
        exported.check_returncode()
        from google.colab import files
        files.download(str(archive))
        ''', 5)]
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(colab=dict(name='m14_mpc_test_light.ipynb',provenance=[]),
                                  kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                                  language_info=dict(name='python')),
                    cells=cells)
    notebook_path = COLAB / "m14_mpc_test_light.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=1) + "\n")
    for name, item in zip(('dependencies','extract','prepare','run','export'), cells[1:]):
        (COLAB / f"mpc_test_cell_{name}.py").write_text(item['source'])
    report = dict(bundle=str(bundle), bundle_sha256=bundle_sha, bytes=len(packed),
                  files=len(files), notebook=str(notebook_path), notebook_bytes=notebook_path.stat().st_size,
                  source_run_fingerprint=source["fingerprint"], checkpoints=checkpoints,
                  run_relative=RUN_RELATIVE)
    (COLAB / "mpc_test_bundle_build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    build()
