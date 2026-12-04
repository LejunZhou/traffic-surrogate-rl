# Verify frozen inputs and prepare an independent cloud manifest/shard plan.
# Fresh objective/feasibility preflight checks use development profile 17 only.
prepared = subprocess.run([sys.executable,'-u',str(LAUNCHER),'prepare','--out',str(RUN),
                           '--source-manifest',str(ROOT/'colab/mpc_source_test_manifest.json'),
                           '--workers','12'],cwd=ROOT,text=True,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
print(prepared.stdout,flush=True)
prepared.check_returncode()
