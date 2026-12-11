"""Run every notebook cell using this interpreter and save outputs atomically."""
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(ROOT / '.local/jupyter'))
Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(parents=True, exist_ok=True)
notebook = nbformat.read(ROOT / 'Project.ipynb', as_version=4)
manager = KernelManager(kernel_name='python3')
manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
client = NotebookClient(notebook, km=manager, timeout=600,
                        resources={'metadata': {'path': str(ROOT)}}, allow_errors=False)
try:
    client.execute()
finally:
    if manager.has_kernel:
        manager.shutdown_kernel(now=True)
for cell in notebook.cells:
    if cell.cell_type == 'code':
        assert cell.execution_count is not None
        assert not any(output.output_type == 'error' for output in cell.outputs)
temporary = ROOT / '.local/executed.ipynb'
nbformat.write(notebook, temporary)
temporary.replace(ROOT / 'Project.ipynb')
print('Executed and saved every code cell without errors.')
