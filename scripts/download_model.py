"""Download only the pinned model and tokenizer, to an ignored local directory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import Config, LOCAL
from huggingface_hub import snapshot_download

config = Config()
print(snapshot_download(config.model, revision=config.model_revision,
                        local_dir=LOCAL / 'base_model',
                        allow_patterns=['config.json', 'generation_config.json',
                                        'model.safetensors', 'tokenizer.json',
                                        'tokenizer_config.json', 'merges.txt', 'vocab.json']), flush=True)
