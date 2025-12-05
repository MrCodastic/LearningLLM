import torch

# 1. Load Data
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Build Vocabulary
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocab size: {vocab_size} characters")

# 3. Create Mappings (Encoder/Decoder)
stoi = { ch:i for i,ch in enumerate(chars) } # String to Integer
itos = { i:ch for i,ch in enumerate(chars) } # Integer to String
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Test it
print(encode("hello"))
print(decode(encode("hello")))

# 4. Prepare Tensor
data = torch.tensor(encode(text), dtype=torch.long)