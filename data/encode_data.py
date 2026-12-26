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
    f"Loaded tokenizer | vocab_size={tokenizer.get_vocab_size()} | bos_id={bos_id} | eos_id={eos_id}"
)


def encode_split(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)
    # makes the folder if not, eitherway makes sure its there
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_ids = []
    story_count = 0

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            # turn that line into python dictionary
            example = json.loads(line)
            story = example["text"].strip()
            if not story:
                continue

            # Encode the story and wrap it with BOS(beg of sequence) and EOS(end of sequence),
            ids = [bos_id] + tokenizer.encode(story).ids + [eos_id]
            # makes sure the first one is bos and last one is eos
            assert ids[0] == bos_id and ids[-1] == eos_id

            # pours those numbers into our all_ids using extend instead of append so we dont use list
            all_ids.extend(ids)
            story_count += 1

    # convert to unit16 (safe since max token ID is 2047 < 65535
    arr = np.asarray(all_ids, dtype=np.uint16)
    arr.tofile(output_path)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\n--- {output_path.name} ---")
    print(f"Stories encoded: {story_count}")
    print(f"Total tokens:    {len(arr):,}")
    print(f"File size:       {file_size_mb:.2f} MB")
    print(f"First 20 IDs:    {arr[:20].tolist()}")


encode_split("data/raw/train.jsonl", "data/processed/train.bin")
encode_split("data/raw/val.jsonl", "data/processed/val.bin")
