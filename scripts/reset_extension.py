"""Back up results and trained weights."""
import sys
import shutil
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, LOCAL

backup = LOCAL / 'backups' / ('extension-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
backup.mkdir(parents=True)
results = ROOT / 'results/extension'
if results.exists():
    shutil.move(str(results), backup / 'results')
    results.mkdir()
    if (backup / 'results/assets.json').exists():
        shutil.copy2(backup / 'results/assets.json', results / 'assets.json')
for name in ['ag_news', 'ag_smoke', 'gsm8k_seed_123', 'gsm8k_seed_2026', 'ag_news_seed_123', 'ag_news_seed_2026']:
    source = LOCAL / name
    # The AG News directory also holds the downloaded test parquet.
    if name == 'ag_news' and source.exists():
        for artifact in ['resume.pt', 'final_model']:
            if (source / artifact).exists():
                destination = backup / name
                destination.mkdir(exist_ok=True)
                shutil.move(str(source / artifact), destination / artifact)
    elif source.exists():
        shutil.move(str(source), backup / name)
print('Previous artifacts archived at', backup)
print('Pinned asset revisions and downloaded assets retained. No files deleted.')
