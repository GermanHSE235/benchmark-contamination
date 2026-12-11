"""Full-parameter causal LM fine-tuning, on assigned members only."""
import time
import numpy as np
import torch


def train_epoch(model, tokenizer, frame, config, device, optimizer, epoch):
    assert set(frame.label) == {1}, 'Controls must never enter fine-tuning.'
    examples = [tokenizer.encode(t, add_special_tokens=False)[:config.max_length]
                for t in frame.text]
    # Per-epoch ordering is reproducible and independent of detector scores.
    order = np.random.default_rng(config.seed + epoch).permutation(len(examples))
    batches = [order[i:i + config.batch_size] for i in range(0, len(order), config.batch_size)]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_tokens = 0
    started = time.perf_counter()
    # Weight accumulation by the actual number of predicted tokens in each group.
    for group_start in range(0, len(batches), config.accumulation_steps):
        group = batches[group_start:group_start + config.accumulation_steps]
        group_tokens = sum(len(examples[i]) - 1 for batch in group for i in batch)
        for indices in group:
            batch = tokenizer.pad({'input_ids': [examples[i] for i in indices]},
                                  padding=True, return_tensors='pt').to(device)
            labels = batch.input_ids.clone()
            labels[batch.attention_mask == 0] = -100
            loss = model(**batch, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite training loss at epoch {epoch}')
            tokens = int((labels[:, 1:] != -100).sum())
            (loss * tokens / group_tokens).backward()
            total_loss += float(loss.detach()) * tokens
            total_tokens += tokens
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f'Train epoch {epoch}: {min(group_start + len(group), len(batches))}'
              f'/{len(batches)} batches, NLL {total_loss / total_tokens:.4f}, '
              f'{time.perf_counter() - started:.1f}s', flush=True)
    return {'epoch': epoch, 'training_nll': total_loss / total_tokens,
            'tokens': total_tokens, 'seconds': time.perf_counter() - started,
            'optimizer_steps': (len(batches) + config.accumulation_steps - 1) // config.accumulation_steps}
