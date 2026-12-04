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
