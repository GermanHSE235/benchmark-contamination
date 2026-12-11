"""Download resources for additional experiments"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LOCAL, ROOT, write_json
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
import json

path = ROOT / 'results/extension/assets.json'
assets = json.loads(path.read_text()) if path.exists() else {}
api = HfApi()
for key, repo, kind in [('embedding', 'sentence-transformers/all-MiniLM-L6-v2', 'model'),
                        ('ag_news', 'fancyzhx/ag_news', 'dataset')]:
    if key not in assets:
        info = api.repo_info(repo, repo_type=kind)
        assets[key] = {'id': repo, 'revision': info.sha,
                       'license': 'apache-2.0' if key == 'embedding' else 'unknown (dataset card)'}
    item = assets[key]
    if kind == 'model':
        snapshot_download(repo, revision=item['revision'], local_dir=LOCAL / 'embedding_model',
                          allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json',
                                          'tokenizer_config.json', 'vocab.txt',
                                          'special_tokens_map.json', 'README.md'])
    else:
        hf_hub_download(repo, 'data/test-00000-of-00001.parquet', repo_type='dataset',
                        revision=item['revision'], local_dir=LOCAL / 'ag_news')
    write_json(path, assets)
    print(key, item, flush=True)
