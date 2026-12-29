import json
from pathlib import Path
from datasets import load_dataset


def save_split_jsonl(split_name, filepath):
    ds = load_dataset("roneneldan/TinyStories", split=split_name)
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    first_story = None

    with filepath.open("w", encoding="utf-8") as f:
        for example in ds:
            text = example["text"].strip()
            if text:
                if first_story is None:
                    first_story = text
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                count += 1

    print(f"Saved {count:,} stories to {filepath}")
    return first_story


first_train = save_split_jsonl("train", "data/raw/train.jsonl")
first_val = save_split_jsonl("validation", "data/raw/val.jsonl")

print("\nFirst train story:\n", first_train)
print("\nFirst val story:\n", first_val)
