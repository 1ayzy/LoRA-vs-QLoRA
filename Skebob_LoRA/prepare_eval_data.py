"""Prepare official held-out WikiText-2 rows using exactly the training tokenizer."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import sentencepiece as spm
from input_data import sha256

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'config.json').read_text())
EXPECTED_ROWS = {'validation': 3760, 'test': 4358}


def build_rows(texts, tokenizer, excluded, length):
    examples, row_ids = [], []
    counts = dict(raw_rows=0, empty_rows=0, short_rows=0, duplicate_blocks=0)
    seen = set(excluded)
    for i, text in enumerate(texts):
        counts['raw_rows'] += 1
        text = text.strip()
        if not text:
            counts['empty_rows'] += 1
            continue
        ids = tokenizer.encode(text, out_type=int)
        if len(ids) < length:
            counts['short_rows'] += 1
            continue
        block = (tokenizer.bos_id(), *ids[:length])
        if block in seen:
            counts['duplicate_blocks'] += 1
            continue
        seen.add(block)
        examples.append(block)
        row_ids.append(i)
    blocks = np.asarray(examples, dtype=np.int32).reshape(-1, length + 1)
    counts.update(examples=len(blocks), target_tokens=len(blocks)*length)
    return blocks, row_ids, counts


def main():
    import duckdb
    from huggingface_hub import hf_hub_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=ROOT/'eval_sources', help='Optional local tokenizer.model, validation.parquet, test.parquet')
    parser.add_argument('--out', type=Path, default=ROOT/'evaluation_data')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok_path = args.source_dir/'tokenizer.model'
    if not tok_path.exists():
        tok_path = Path(hf_hub_download(CFG['base_model'], 'tokenizer.model', revision=CFG['base_revision']))
    if sha256(tok_path) != CFG['tokenizer_sha256']:
        raise ValueError('Tokenizer checksum mismatch')
    tokenizer = spm.SentencePieceProcessor(model_file=str(tok_path))
    if tokenizer.bos_id() != CFG['bos_token_id'] or tokenizer.vocab_size() != CFG['vocab_size']:
        raise ValueError('Unexpected tokenizer')
    train = np.load(ROOT/'inputs/train_ids.npy', allow_pickle=False)
    reference = json.loads((ROOT/'lora_t4/run.json').read_text())
    if sha256(ROOT/'inputs/train_ids.npy') != reference['input_sha256']['train_ids']:
        raise ValueError('Training data checksum mismatch')
    length = CFG['targets_per_example']
    if train.shape != (CFG['train_examples'], length+1):
        raise ValueError('Unexpected train shape')
    seen = {tuple(map(int, row)) for row in train}
    manifest = dict(dataset=CFG['dataset'], config=CFG['dataset_config'], dataset_revision=CFG['dataset_revision'], model_revision=CFG['base_revision'], tokenizer_sha256=sha256(tok_path), train_sha256=sha256(ROOT/'inputs/train_ids.npy'), train_examples=len(train), targets_per_example=length, policy='All eligible official rows in original order; strip, no EOS, first 64 tokens, BOS; exclude exact duplicate token blocks against used train, within split and between validation/test', splits={})
    for split in ('validation','test'):
        path = args.source_dir/f'{split}.parquet'
        local = path.exists()
        if not local:
            path = Path(hf_hub_download(CFG['dataset'], f"{CFG['dataset_config']}/{split}-00000-of-00001.parquet", repo_type='dataset', revision=CFG['dataset_revision']))
        with duckdb.connect(config={'threads':1}) as con:
            texts = (row[0] for row in con.execute('SELECT text FROM read_parquet(?)',[str(path)]).fetchall())
            blocks, rows, counts = build_rows(texts, tokenizer, seen, length)
        if counts['raw_rows'] != EXPECTED_ROWS[split] or not len(blocks):
            raise ValueError(f'Unexpected {split} row count: {counts}')
        seen.update(tuple(map(int, row)) for row in blocks)
        out = args.out/f'{split}_ids.npy'
        np.save(out, blocks)
        row_path = args.out/f'{split}_rows.csv'
        with row_path.open('w', newline='') as f:
            w = csv.writer(f); w.writerow(['example_index','upstream_row_0based']); w.writerows(enumerate(rows))
        manifest['splits'][split] = dict(**counts, source_sha256=sha256(path), ids_sha256=sha256(out), rows_sha256=sha256(row_path), source_origin='local override (verify provenance)' if local else 'pinned Hugging Face revision')
        print(split, counts)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    # Save the verified tokenizer alongside generated arrays for portable evaluation.
    (args.out/'tokenizer.model').write_bytes(tok_path.read_bytes())

if __name__ == '__main__':
    main()
