"""Score supplied text with a target model and the untouched reference model."""
import argparse
from pathlib import Path
from .config import Config, choose_device
import pandas as pd
from transformers import AutoModelForCausalLM
from .run_experiment import load_model
from .detectors import score_frame, add_reference


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--text-file', required=True)
    parser.add_argument('--target', default='.local/main/final_model')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    text = Path(args.text_file).read_text()
    frame = pd.DataFrame([{'example_id': 0, 'label': -1, 'partition': 'inference',
                           'text': text, 'question': text, 'answer': text}])
    device = choose_device(args.device)
    reference, tokenizer = load_model(device)
    base = score_frame(reference, tokenizer, frame, Config(), device)
    del reference
    target = AutoModelForCausalLM.from_pretrained(args.target, attn_implementation='sdpa').to(device)
    scores = score_frame(target, tokenizer, frame, Config(), device)
    print(add_reference(scores, base).to_json(orient='records', indent=2))
