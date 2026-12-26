from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
import json

# create an initially empty BPE tokenizer
tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

# prepare text for BPE by splitting it into byte-level units
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

# decoder reconstructs text from tokens
tokenizer.decoder = decoders.ByteLevel()

special_tokens = ["[UNK]", "<|pad|>", "<|bos|>", "<|eos|>"]


def story_iterator():
    with open("data/raw/train.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            example = json.loads(line)
            story = example["text"].strip()
            if story:
                yield story


trainer = trainers.BpeTrainer(
    vocab_size=2048,
    min_frequency=2,
    special_tokens=special_tokens,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True,
)

tokenizer.train_from_iterator(story_iterator(), trainer=trainer, length=18000)
tokenizer.save("tokenizer/minigpt_tokenizer.json")


# testing the tokenizer
print("Vocab size:", tokenizer.get_vocab_size())
print("Special token IDs:", {tok: tokenizer.token_to_id(tok) for tok in special_tokens})

vocab = tokenizer.get_vocab()
print("Sample vocab tokens:", list(vocab.keys())[:15])

samples = [
    "I love machine learning.",
    "Once upon a time, there was a little boy.",
    "Transformers are fascinating!",
    "unbelievable",
]

for text in samples:
    enc = tokenizer.encode(text)
    decoded = tokenizer.decode(enc.ids)
    print("\nOriginal:", text)
    print("Tokens:", enc.tokens)
    print("IDs:", enc.ids)
    print("Decoded:", decoded)
