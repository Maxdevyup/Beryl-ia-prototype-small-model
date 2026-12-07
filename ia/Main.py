import torch
from tokenizer import tokenizerequest, get_vocab_size, tokentoword
import torch.nn.functional as F
from model import Prototypemodel
import config
from pathlib import Path

#set device
device = config.get_device()
print(f"Running on: {device}")

# Load model once before the chat loop
weights_path = Path(config.WEIGHTS_PATH)
if not weights_path.is_absolute():
    weights_path = Path(__file__).resolve().parent / weights_path
if not weights_path.is_file():
    raise FileNotFoundError(f"Model weights not found: {weights_path}")

model = Prototypemodel(**config.get_model_config(get_vocab_size())).to(device)
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval()

total = sum(p.numel() for p in model.parameters())
print("parametre charger:", total)

#set temp
temperature = config.TEMPERATURE
if temperature <= 0:
    raise ValueError("TEMPERATURE must be greater than zero")

buffrequest = ""

while True:
    #request
    request = input("Any question ? ")
    if request == "/quit":
        break

    #send request to the tokenizer
    try:
        tokenizedrequest = tokenizerequest(buffrequest + "<user> "+request+"\n<bot>")
    except ValueError as error:
        print(f"Question non prise en charge : {error}")
        continue

    x = torch.tensor(tokenizedrequest, dtype=torch.long, device=device)
    prompt_len = len(tokenizedrequest)
    generated = ""

    with torch.no_grad():
        for i in range(config.MAX_NEW_TOKENS):
            idx_cond = x[-config.BLOCK_SIZE:].unsqueeze(0)  # Shape: [1, T]
            logits = model(idx_cond)
            lastlogits = logits[0, -1, :] / temperature

            v, _ = torch.topk(lastlogits, k=min(8, lastlogits.numel()))
            lastlogits[lastlogits < v[-1]] = float("-inf")
            probs = F.softmax(lastlogits, dim=-1)
            ProbID = torch.multinomial(probs, num_samples=1)

            x = torch.cat([x, ProbID])

            # Decode full generated sequence so BPE merges spaces/subwords properly
            generated = "".join(tokentoword(x[prompt_len:].tolist()))
            if "<end>" in generated or "<user>" in generated:
                break

    reply = generated.split("<end>")[0].split("<user>")[0].strip()
    buffrequest += "<user> " + request + "\n<bot> " + reply + "<end>\n"
    print(f"Basalt : {reply}")