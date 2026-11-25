import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
scripts = ['01_build_caste_blind_hvi.py','02_caste_composition_and_mechanisms.py','03_build_caste_specific_hvi.py','04_robustness_checks.py','05_spatial_analysis.py','06_pm25_joint_exposure.py','07_airnow_validation.py','08_make_figures.py']

print('\n' + '='*78)
print('TELANGANA CASTE-HEAT REPRODUCIBILITY PIPELINE')
print('='*78)

for script in scripts:
    path = HERE / script
    print('\n' + '-'*78)
    print('RUNNING:',script)
    print('-'*78)
    result = subprocess.run([sys.executable,str(path)],cwd=str(HERE.parent))
    if result.returncode != 0:
        raise SystemExit(f'Pipeline stopped because {script} returned exit code {result.returncode}.')

print('\n' + '='*78)
print('ALL SCRIPTS COMPLETED SUCCESSFULLY')
print('='*78)
