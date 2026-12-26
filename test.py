# import torch

# print("PyTorch:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
# print("CUDA version:", torch.version.cuda)

# if torch.cuda.is_available():
#     print("GPU:", torch.cuda.get_device_name(0))

#     memory = torch.cuda.get_device_properties(0).total_memory
#     print("VRAM:", round(memory / (1024 ** 3), 2), "GB")


# from datasets import load_dataset

# dataset = load_dataset("roneneldan/TinyStories", split="train", streaming=True)


# def story_iterator():
#     for i, example in enumerate(dataset):
#         if i == 19999:
#             break

#         story = example["text"].strip()
#         if story:
#             yield story


# from tokenizers import Tokenizer

# tokenizer = Tokenizer.from_file("tokenizer/minigpt_tokenizer.json")

# print(tokenizer.get_vocab_size())
import json
import numpy as np


def story_iterator():
    with open("data/raw/train.jsonl", "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == 0:
                example = json.loads(line)
                print(f"Length of the story: {len(example['text'])}")
            else:
                break


story_iterator()

train_data = np.fromfile("data/processed/train.bin", dtype=np.uint16)
print("1. Data type:", type(train_data), "| element dtype:", train_data.dtype)

# train_data = np.array([2, 433, 445, 3, 2, 100, 3])
# [True, False, False, False, True, False, False]
bos_count = int(np.sum(train_data == 2))
eos_count = int(np.sum(train_data == 3))
print(f"5. BOS count: {bos_count} | EOS count: {eos_count}")

print("First 15 token IDs:", train_data[:15].tolist())
