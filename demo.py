"""
demo.py — quick smoke-test using random tensors (no real data needed).
Run this to verify the model architecture is wired up correctly.

    python demo.py
"""
import torch
from model import Encoder, DecoderWithAttention

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

VOCAB_SIZE = 10000
BATCH = 4
CAP_LEN = 20

encoder = Encoder(encoded_image_size=14).to(device)
decoder = DecoderWithAttention(
    attention_dim=512,
    embed_dim=512,
    decoder_dim=512,
    vocab_size=VOCAB_SIZE,
    dropout=0.5,
).to(device)

# --- Forward pass ---
dummy_images = torch.randn(BATCH, 3, 224, 224).to(device)
dummy_caps   = torch.randint(4, VOCAB_SIZE, (BATCH, CAP_LEN)).to(device)
dummy_lens   = torch.full((BATCH, 1), CAP_LEN, dtype=torch.long).to(device)

enc_out = encoder(dummy_images)
print(f'Encoder output shape: {enc_out.shape}')   # (4, 14, 14, 2048)

preds, sorted_caps, decode_lengths, alphas, _ = decoder(enc_out, dummy_caps, dummy_lens)
print(f'Decoder predictions shape: {preds.shape}')  # (4, CAP_LEN-1, VOCAB_SIZE)
print(f'Alphas shape: {alphas.shape}')              # (4, CAP_LEN-1, 196)

# --- Beam search ---
word_map = {'<pad>': 0, '<start>': 1, '<end>': 2, '<unk>': 3}
word_map.update({f'word{i}': i + 4 for i in range(VOCAB_SIZE - 4)})

single_img = torch.randn(1, 3, 224, 224).to(device)
enc_single = encoder(single_img)
caption = decoder.generate(enc_single, word_map, beam_size=3, max_steps=20)
print(f'Sample caption (random weights, meaningless): {caption}')

print('\nAll checks passed.')
