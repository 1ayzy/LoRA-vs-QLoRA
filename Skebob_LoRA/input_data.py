"""Rebuild only the batches consumed by this LoRA run, from the upstream train split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(parquet, tokenizer_path, dest, cfg):
    import duckdb
    import sentencepiece as spm

    assert sha256(parquet) == cfg["train_file_sha256"]
    assert sha256(tokenizer_path) == cfg["tokenizer_sha256"]
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    assert tokenizer.bos_id() == cfg["bos_token_id"]
    # One physical Parquet file, read serially to preserve original row indices.
    con = duckdb.connect(config={"threads": 1})
    texts = con.execute("SELECT text FROM read_parquet(?)", [str(parquet)]).fetchall()
    con.close()
    rng = np.random.default_rng(cfg["selection_seed"])
    positions = cfg["targets_per_example"]
    examples, row_ids = [], []
    for row in rng.permutation(len(texts)):
        text = texts[row][0].strip()
        if not text:
            continue
        tokens = tokenizer.encode(text, out_type=int)
        if len(tokens) >= positions:
            examples.append([tokenizer.bos_id()] + tokens[:positions])
            row_ids.append(int(row))
            if len(examples) == cfg["train_examples"]:
                break
    if len(examples) != cfg["train_examples"]:
        raise ValueError("Too few eligible training rows")
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "train_ids.npy", np.array(examples, dtype=np.int32))
    shuffle = np.random.default_rng(cfg["seed"])
    order = [shuffle.permutation(len(examples)) for _ in range(cfg["epochs"])]
    np.save(dest / "epoch_order.npy", np.array(order, dtype=np.int32))
    with (dest / "source_rows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["example_index", "upstream_train_row_0based"])
        writer.writerows(enumerate(row_ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("tokenizer_model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("rebuilt_inputs"))
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).parent / "config.json").read_text())
    build(args.train_parquet, args.tokenizer_model, args.out, cfg)
