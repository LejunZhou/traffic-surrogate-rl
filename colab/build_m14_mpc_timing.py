"""Build self-contained timing notebook from an explicit local allowlist."""
from pathlib import Path
import base64
import gzip
import hashlib
import io
import json
import tarfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]
marker=ROOT/'m14/runs/study/mpc_three_seed_20260925/eval/mpc_s0_test.request.json'
cfg=json.loads(marker.read_text())['request']['environment']
ensemble=ROOT/'m14'/cfg['ensemble_dir'].split('/m14/',1)[1]
files=sorted((ROOT/'m14/src').rglob('*.py'))
files += [ROOT/'m14/configs'/name for name in ('scenario.yaml','demand.yaml','profiles/val.json')]
files += [ROOT/'m14/scripts/mpc_diag'/name for name in ('diag_mpc.py','comparison_mpc.py','run_comparison.py')]
files += [marker,ensemble/'manifest.json']+sorted(ensemble.glob('member_*/best.pt'))
files += [ROOT/'colab'/name for name in ('mpc_timing_benchmark.py','mpc_timing_snapshots.json')]
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w') as archive:
    for p in files:
        archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    data=json.dumps(manifest,indent=2).encode()
    info=tarfile.TarInfo('colab/mpc_timing_bundle_manifest.json');info.size=len(data)
    archive.addfile(info,io.BytesIO(data))
payload=gzip.compress(buf.getvalue(),compresslevel=6)
encoded=base64.b64encode(payload).decode()
sha=hashlib.sha256(payload).hexdigest()

def markdown(s):
    return dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip()+'\n')
def code(s):
    return dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=textwrap.dedent(s).strip()+'\n')

cells=[markdown('''
# M14 MPC: Colab CPU timing probe
Runs the existing **Projected Adam** controller without source changes, on frozen states
from **development profile 17**. No final test trajectories are run, and no training is performed.

The 12 configurations use three saved states × horizons 120/60 × free actions/six blocks.
Each runs once for **10 updates** and once with the existing **one-second budget**.
All solves have zero terminal cost and one CPU thread. GPU inventory is shown; the existing
controller is CPU-only. **Faster CPU hardware mainly fits more updates into one second**, rather
than proportionally reducing the duration of a complete MPC evaluation episode.

Use **Runtime → Run all**. Existing Torch, NumPy and SciPy are preserved when installed.
SUMO and TraCI are pinned to 1.27.1 for dependency consistency. This is a timing probe,
not a matched final performance evaluation. Output is `/content/traffic-surrogate-rl/mpc_timing_results.json`.
'''),code('''
import importlib.util, importlib.metadata, os, subprocess, sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
print('Existing versions:', {p: (importlib.metadata.version(p) if importlib.util.find_spec(p) else 'missing') for p in ('torch','numpy','scipy')})
packages=[]
for module,package in [('numpy','numpy'),('scipy','scipy'),('torch','torch'),('yaml','PyYAML'),('gymnasium','gymnasium')]:
    if importlib.util.find_spec(module) is None:
        packages.append(package)
for package in ('eclipse-sumo','traci'):
    try:
        installed=importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        installed=None
    if installed != '1.27.1':
        packages.append(package+'==1.27.1')
if packages:
    print('Installing:', packages)
    subprocess.check_call([sys.executable,'-m','pip','install','-q',*packages])
else:
    print('Dependencies already available.')
''')]
extract="""import base64,gzip,hashlib,io,json,tarfile
from pathlib import Path
ROOT=Path('/content/traffic-surrogate-rl')
ROOT.mkdir(parents=True,exist_ok=True)
PAYLOAD_B64=(\n""" + '\n'.join(repr(encoded[i:i+120]) for i in range(0,len(encoded),120)) + "\n)\n" + f"""packed=base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(packed).hexdigest()=={sha!r}
with tarfile.open(fileobj=io.BytesIO(gzip.decompress(packed)),mode='r:') as archive:
    for member in archive.getmembers():
        target=(ROOT/member.name).resolve()
        assert ROOT.resolve() in target.parents and member.isfile(), member.name
    archive.extractall(ROOT)
manifest=json.loads((ROOT/'colab/mpc_timing_bundle_manifest.json').read_text())
for path,expected in manifest.items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
print('Verified',len(manifest),'bundled files; seed-0 ensemble; validation snapshots only.')
del PAYLOAD_B64,packed
"""
cells += [code(extract),code('''
import subprocess,sys
subprocess.run([sys.executable,str(ROOT/'colab/mpc_timing_benchmark.py'),'--out',str(ROOT/'mpc_timing_results.json')],check=True,cwd=ROOT)
'''),code('''
import json,statistics
report=json.loads((ROOT/'mpc_timing_results.json').read_text())
print('Status:',report['status'])
print('CPU:',report['hardware']['cpu'])
print('GPU:',report['hardware']['gpu_inventory'])
print('Torch:',report['hardware']['torch'],'/ solve device:',report['hardware']['solver_device'])
for H in (120,60):
    for rep in ('free','blocks6'):
        same=[r for r in report['results'] if r['nominal_horizon']==H and r['representation']==rep]
        fixed=[r['seconds'] for r in same if r['mode']=='fixed_10_updates']
        budget=[r['iterations'] for r in same if r['mode']=='one_second_budget']
        print(f"H={H:3d} {rep:7s}: mean fixed-10 time={statistics.mean(fixed):.3f}s; mean updates/1s={statistics.mean(budget):.1f}")
print(report['interpretation'])
print('Full JSON:',ROOT/'mpc_timing_results.json')
''')]
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(colab=dict(name='m14_mpc_timing.ipynb',provenance=[]),kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),cells=cells)
for i,cell in enumerate(cells):
    cell['id']=f'mpc-timing-{i}'
out=ROOT/'colab/m14_mpc_timing.ipynb'
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(json.dumps(dict(notebook=str(out),bytes=out.stat().st_size,payload_bytes=len(payload),files=len(files),payload_sha256=sha)))
# Lightweight alternative for browser clients that struggle with large notebook cells.
bundle_path=ROOT/'colab/m14_mpc_timing_bundle.tar.gz'
bundle_path.write_bytes(payload)
light_extract=(extract[:extract.index('PAYLOAD_B64=')]
 + "from google.colab import files\nprint('Choose m14_mpc_timing_bundle.tar.gz from the local colab folder.')\nuploaded=files.upload()\npacked=uploaded['m14_mpc_timing_bundle.tar.gz']\n"
 + extract[extract.index('assert hashlib.sha256(packed)'):]).replace('del PAYLOAD_B64,packed','del uploaded,packed')
light_nb=json.loads(json.dumps(nb))
light_nb['metadata']['colab']['name']='m14_mpc_timing_light.ipynb'
light_nb['cells'][0]['source']+='\nLightweight version: when requested, upload the companion `m14_mpc_timing_bundle.tar.gz`.\n'
light_nb['cells'][2]=code(light_extract)
light_nb['cells'][2]['id']='mpc-timing-2'
light_out=ROOT/'colab/m14_mpc_timing_light.ipynb'
light_out.write_text(json.dumps(light_nb,indent=1)+'\n')
print(json.dumps(dict(light_notebook=str(light_out),bytes=light_out.stat().st_size,bundle=str(bundle_path),bundle_bytes=bundle_path.stat().st_size)))
