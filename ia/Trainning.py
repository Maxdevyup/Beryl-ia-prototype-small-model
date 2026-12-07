from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from tokenizer import tokenizerequest, get_vocab_size
from model import Prototypemodel
import config

PROJECT_DIR = Path(__file__).resolve().parent
training_path = Path(config.TRAINING_TYPE)
if not training_path.is_absolute():
    training_path = PROJECT_DIR / training_path
weights_path = Path(config.WEIGHTS_PATH)
if not weights_path.is_absolute():
    weights_path = PROJECT_DIR / weights_path

device = config.get_device()
print(f"Running on: {device}")

with training_path.open("r", encoding="utf-8") as f:
    texte = f.read()

data = torch.tensor(tokenizerequest(texte), dtype=torch.long, device=device)
block_size = config.BLOCK_SIZE
batch_size = config.BATCH_SIZE
vocab_size = get_vocab_size()

if block_size <= 0:
    raise ValueError("BLOCK_SIZE must be positive")
if batch_size <= 0:
    raise ValueError("BATCH_SIZE must be positive")
if len(data) <= block_size:
    raise ValueError(
        f"Training data must contain more than {block_size} tokens; got {len(data)}"
    )
if config.LOG_INTERVAL <= 0:
    raise ValueError("LOG_INTERVAL must be positive")


USER_ID, BOT_ID, END_ID = tokenizerequest("<user><bot><end>")
targets = torch.full_like(data, -100)
in_bot_turn = False
for idx, tok in enumerate(data.tolist()):
    if tok == BOT_ID:
        in_bot_turn = True
        continue
    if in_bot_turn:
        targets[idx] = tok
        if tok in (END_ID, USER_ID):
            in_bot_turn = False

offsets = torch.arange(block_size, device=device)
use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()


def get_batch():
    starts = torch.randint(len(data) - block_size, (batch_size,), device=device)
    positions = starts.unsqueeze(1) + offsets
    return data[positions], targets[positions + 1]

# Load existing weights if fine-tuning

model = Prototypemodel(**config.get_model_config(vocab_size)).to(device)

if weights_path.exists():
    model.load_state_dict(torch.load(weights_path, map_location=device))
    lr = config.FINE_TUNING_LEARNING_RATE
else:
    lr = config.LEARNING_RATE


optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

for step in range(config.TRAINING_STEPS):
    xb, yb = get_batch()
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_amp
        else nullcontext()
    )
    with autocast_context:
        logits = model(xb)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, vocab_size),
              yb.reshape(-1),
            ignore_index=-100,
        )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % config.LOG_INTERVAL == 0:
        print(f"step {step} | Loss : {loss.item():.4f}")

    if step % 100 == 0 and step != 0:
        torch.save(model.state_dict(), weights_path)
        print("weight as been saved !")

# save weight
torch.save(model.state_dict(), weights_path)
print("training complete, weight save")