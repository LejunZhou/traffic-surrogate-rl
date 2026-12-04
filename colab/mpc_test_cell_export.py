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
