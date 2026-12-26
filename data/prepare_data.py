import json
import random
from pathlib import Path
from datasets import load_dataset

dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

stories = []

for example in dataset:
    story = example["text"].strip()
    if story:
        stories.append(story)
        if len(stories) == 20000:
            break
print("Total stories collected:", len(stories))

random.Random(42).shuffle(stories)
split_index = int(len(stories) * 0.9)
train_stories = stories[:split_index]
val_stories = stories[split_index:]

print("Train stories:", len(train_stories))
print("Val stories:", len(val_stories))


# helper function to save as JSONL
def save_jsonl(items, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        for text in items:
            json_line = json.dumps({"text": text}, ensure_ascii=False)
            f.write(json_line + "\n")


save_jsonl(train_stories, "data/raw/train.jsonl")
save_jsonl(val_stories, "data/raw/val.jsonl")

print("\nFirst train story:\n", train_stories[0])
print("\nFirst val story:\n", val_stories[0])
