#fully vibecoded part
from pathlib import Path
from datasets import load_dataset

OUT_DIR = Path(__file__).resolve().parent

# 1. Pretraining (Cosmopedia v2: skip math/code, keep general topics)
MAX_PRETRAIN_DOCS = 25000
EXCLUDED_AUDIENCES = {"researchers", "college_students"}

ds_cosmo = load_dataset("HuggingFaceTB/cosmopedia-v2", "cosmopedia-v2", split="train", streaming=True)

pretrain_docs = []
for ex in ds_cosmo:
    if len(pretrain_docs) >= MAX_PRETRAIN_DOCS:
        break
    if ex.get("audience") not in EXCLUDED_AUDIENCES:
        text = ex["text"].strip()
        if text:
            pretrain_docs.append(f"{text}\n<end>")

(OUT_DIR / "pretrain.txt").write_text("\n".join(pretrain_docs), encoding="utf-8")
print(f"pretrain.txt generated: {len(pretrain_docs)} docs")

# 2. SFT (SmolTalk: everyday-conversations + short conversational magpie)
CONV_CATEGORIES = {"information-seeking", "advice-seeking", "brainstorming", "roleplay", "creative-writing"}
MAX_MAGPIE_SAMPLES = 25000

ds_everyday = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
ds_magpie = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train", streaming=True)

def is_clean_conv(msgs):
    if not (2 <= len(msgs) <= 4) or msgs[0]["role"] == "system":
        return False
    return all(len(m["content"].strip()) <= 500 for m in msgs)

def format_conv(msgs):
    lines = [f"{'<user>' if m['role'] == 'user' else '<bot>'} {m['content'].strip()}" for m in msgs]
    lines.append("<end>")
    return "\n".join(lines)

sft_blocks = [format_conv(ex["messages"]) for ex in ds_everyday if is_clean_conv(ex["messages"])]

magpie_count = 0
for ex in ds_magpie:
    if magpie_count >= MAX_MAGPIE_SAMPLES:
        break
    if ex.get("category") in CONV_CATEGORIES and is_clean_conv(ex["messages"]):
        sft_blocks.append(format_conv(ex["messages"]))
        magpie_count += 1

(OUT_DIR / "sft.txt").write_text("\n".join(sft_blocks), encoding="utf-8")
print(f"sft.txt generated: {len(sft_blocks)} conversations")