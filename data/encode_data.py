import json
from pathlib import Path
import tokenize
import numpy as np
from tokenizers import Tokenizer

# loads the BPE that has been trained
tokenizer = Tokenizer.from_file("tokenizer/minigpt_tokenizer.json")

# token to id, looks for the integer IDs
bos_id = tokenizer.token_to_id("<|bos|>")
eos_id = tokenizer.token_to_id("<|eos|>")

# assert makes sure we fail loudly if the tokenizer didnt have those special tokens
assert bos_id is not None and eos_id is not None, "BOS or EOS token missing!"
print(
    f"Loaded tokenizer | vocab_size={tokenizer.get_vocab_size()} | bos_id={bos_id} | eos_id={eos_id}",
    flush=True,
)


def encode_split(input_path, output_path, log_every=10_000, batch_size=1_000):
    input_path = Path(input_path)
    output_path = Path(output_path)
    # makes the folder if not, eitherway makes sure its there
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # remove any old binary file before streaming appends
    if output_path.exists():
        output_path.unlink()

    story_count = 0
    token_count = 0
    first_twenty = []
    batch_texts = []

    def flush_batch(texts):
        nonlocal story_count, token_count, first_twenty
        if not texts:
            return

        # encode stories in a batch to avoid building one giant list in memory
        encodings = tokenizer.encode_batch(texts)
        chunk_ids = []
        for enc in encodings:
            # Encode the story and wrap it with BOS(beg of sequence) and EOS(end of sequence),
            ids = [bos_id] + enc.ids + [eos_id]
            # makes sure the first one is bos and last one is eos
            assert ids[0] == bos_id and ids[-1] == eos_id

            # pours those numbers into our chunk_ids using extend instead of append so we dont use list
            chunk_ids.extend(ids)
            story_count += 1

        if len(first_twenty) < 20:
            needed = 20 - len(first_twenty)
            first_twenty.extend(chunk_ids[:needed])

        # convert to unit16 (safe since max token ID is 2047 < 65535
        arr = np.asarray(chunk_ids, dtype=np.uint16)
        # stream-append to disk so RAM stays flat on large splits
        with output_path.open("ab") as out_f:
            arr.tofile(out_f)
        token_count += len(arr)

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            # turn that line into python dictionary
            example = json.loads(line)
            story = example["text"].strip()
            if not story:
                continue

            batch_texts.append(story)

            if len(batch_texts) >= batch_size:
                flush_batch(batch_texts)
                batch_texts.clear()

                # log progress periodically so it doesn't look frozen
                if story_count % log_every == 0:
                    size_mb = output_path.stat().st_size / (1024 * 1024)
                    print(
                        f"[{output_path.name}] stories={story_count:,} | tokens={token_count:,} | {size_mb:.1f} MB",
                        flush=True,
                    )

        flush_batch(batch_texts)

    file_size_mb = (
        output_path.stat().st_size / (1024 * 1024) if output_path.exists() else 0.0
    )
    print(f"\n--- {output_path.name} ---", flush=True)
    print(f"Stories encoded: {story_count}", flush=True)
    print(f"Total tokens:    {token_count:,}", flush=True)
    print(f"File size:       {file_size_mb:.2f} MB", flush=True)
    print(f"First 20 IDs:    {first_twenty}", flush=True)


encode_split("data/raw/train.jsonl", "data/processed/train.bin")
encode_split("data/raw/val.jsonl", "data/processed/val.bin")
