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
