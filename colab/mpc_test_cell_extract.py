import gzip, hashlib, io, json, tarfile
from pathlib import Path
ROOT = Path('/content/traffic-surrogate-rl-fulltest')
ROOT.mkdir(parents=True,exist_ok=True)
bundle = Path('/content/m14_mpc_test_bundle.tar.gz')
assert bundle.is_file(), 'Upload m14_mpc_test_bundle.tar.gz using the Files sidebar first.'
packed = bundle.read_bytes()
assert hashlib.sha256(packed).hexdigest() == '6e54afeaa7d71a90416b5d9db2c8969287e729bc9feb2173d6ad53a924013527', 'Bundle SHA256 mismatch'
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
RUN = ROOT/'m14/runs/study/mpc_projected_adam_colab_v6e_20261009'
LAUNCHER = ROOT/'m14/scripts/mpc_diag/run_sharded_test_comparison.py'
