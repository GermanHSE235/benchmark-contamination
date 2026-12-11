"""Check repository submission requirements."""
import json
import re
import subprocess
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT).decode().split('\0')
files = sorted(set(name for name in files if name))
assert files
for name in files:
    path = ROOT / name
    assert path.is_file(), name
    assert not any(part in {'.local', '.venv', 'venv', '__pycache__', '.idea', '.aws'} for part in path.relative_to(ROOT).parts), name
    assert path.suffix not in {'.pt', '.pth', '.bin', '.safetensors', '.arrow', '.parquet'}, name
    assert path.stat().st_size < 50_000_000, name
    if path.suffix in {'.py', '.md', '.json', '.ipynb', '.txt', '.yml', '.yaml', '.csv'}:
        value = path.read_text()
        assert not re.search(r'(?:hf_|gh[pousr]_)[A-Za-z0-9]{25,}', value), f'Possible credential in {name}'
        assert not re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----', value), name
    if path.suffix == '.csv':
        header = set(path.read_text().splitlines()[0].split(','))
        assert not header.intersection({'question', 'answer', 'text', 'context'}), f'Raw dataset fields in {name}'
notebooks = [name for name in files if name.endswith('.ipynb')]
for name in notebooks:
    notebook = nbformat.read(ROOT / name, as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    assert [cell.execution_count for cell in cells] == list(range(1, len(cells)+1)), name
    assert not any(output.output_type == 'error' for cell in cells for output in cell.outputs), name
required = ['README.md', 'requirements.txt', 'Project.ipynb', 'report.md', 'presentation.md',
            'src/data_preparation.py', 'src/evaluate.py', 'results/main/metrics.csv', 'results/extension/metrics.csv']
assert all(name in files for name in required)
assert json.loads((ROOT / 'results/main/completion.json').read_text())['completed']
print(f'Audited {len(files)} tracked or untracked intended files and {len(notebooks)} executed notebook(s).')
print('No raw dataset columns, model weights, environments, detected credentials, or files >=50 MB found.')
print('Nothing was staged, committed, pushed, or published.')
