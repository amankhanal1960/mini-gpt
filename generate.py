import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model.gpt import GPTLanguageModel

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = "checkpoints/gpt_2/best.pt"
TOKENIZER_PATH = "tokenizer/minigpt_tokenizer.json"

MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 40


# Load tokenizer
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

bos_id = tokenizer.token_to_id("<|bos|>")
eos_id = tokenizer.token_to_id("<|eos|>")

if bos_id is None or eos_id is None:
    raise ValueError("BOS or EOS token was not found in tokenizer.")


# Load trained model
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)

model_config = checkpoint["model_config"]

model = GPTLanguageModel(**model_config).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Model loaded successfully!")
print("Parameters:", sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def generate(model, idx, max_new_tokens=200, temperature=0.8, top_k=40, eos_id=None):
    model.eval()

    for _ in range(max_new_tokens):

        # Keep only the most recent context-length tokens
        idx_cond = idx[:, -model.context_length :]

        # Forward pass
        logits = model(idx_cond)

        # Get predictions for the last position
        logits = logits[:, -1, :]

        # Temperature sampling
        logits = logits / temperature

        # Top-k sampling
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k)
            threshold = values[:, [-1]]

            logits[logits < threshold] = float("-inf")

        # Convert logits into probabilities
        probabilities = F.softmax(logits, dim=-1)

        # Sample the next token
        next_token = torch.multinomial(probabilities, num_samples=1)

        # Append the new token to the sequence
        idx = torch.cat((idx, next_token), dim=1)

        # Stop if EOS is generated
        if eos_id is not None and next_token.item() == eos_id:
            break

    return idx


# Generate a story
prompt = "Max here is a very cool boy, he is always dancing"

encoded = tokenizer.encode(prompt).ids

# Add BOS token because our training stories started with BOS
input_ids = [bos_id] + encoded

input_tensor = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

output = generate(
    model,
    input_tensor,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_k=TOP_K,
    eos_id=eos_id,
)

generated_text = tokenizer.decode(output[0].tolist(), skip_special_tokens=True)

print("\n" + "=" * 60)
print("GENERATED STORY")
print("=" * 60)
print(generated_text)
print("=" * 60)
