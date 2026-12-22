from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
for script in ('download_data.py','unsupervised.py','supervised.py','redraw_publication_figures.py'):
    print(f'Running {script} ...',flush=True)
    subprocess.run([sys.executable,str(ROOT/script)],cwd=str(ROOT),check=True)
print('All results and publication figures are available.',flush=True)
