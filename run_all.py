from pathlib import Path
import subprocess
import sys
for script in ('ecg.py','news.py','plots.py','verify.py'):
    subprocess.run([sys.executable,str(Path(__file__).with_name(script))],check=True)
