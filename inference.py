import argparse
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from PIL import Image

from model import Encoder, DecoderWithAttention


def parse_args():
    p = argparse.ArgumentParser(description='Generate a caption for an image')
    p.add_argument('--image',      required=True, help='Path to input image')
    p.add_argument('--checkpoint', required=True, help='Path to model checkpoint (.pt)')
    p.add_argument('--beam_size',  type=int, default=5)
    p.add_argument('--show_att',   action='store_true', help='Visualize attention weights')
    return p.parse_args()


def load_image(path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0), img  # (1, 3, 224, 224), raw PIL


def visualize_attention(image, caption_words, alphas, enc_size=14):
    """Plot each word with its attention heatmap overlay."""
    image = image.resize((enc_size * 16, enc_size * 16), Image.LANCZOS)
    n_words = len(caption_words)
    cols = 4
    rows = (n_words + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()

    for t, (word, alpha) in enumerate(zip(caption_words, alphas)):
        ax = axes[t]
        ax.imshow(image)
        att_map = alpha.reshape(enc_size, enc_size)
        att_up = np.array(Image.fromarray((att_map * 255).astype(np.uint8))
                          .resize((enc_size * 16, enc_size * 16), Image.LANCZOS))
        ax.imshow(att_up, alpha=0.5, cmap='hot')
        ax.set_title(word, fontsize=10)
        ax.axis('off')

    for ax in axes[n_words:]:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('attention.png', dpi=150)
    print('Attention visualization saved to attention.png')
    plt.show()


@torch.no_grad()
def caption_image(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device)
    word_map = ckpt['word_map']

    encoder = Encoder().to(device)
    decoder = DecoderWithAttention(
        attention_dim=512, embed_dim=512, decoder_dim=512,
        vocab_size=len(word_map)
    ).to(device)
    encoder.load_state_dict(ckpt['encoder'])
    decoder.load_state_dict(ckpt['decoder'])
    encoder.eval()
    decoder.eval()

    img_tensor, raw_img = load_image(args.image)
    img_tensor = img_tensor.to(device)

    features = encoder(img_tensor)
    caption = decoder.generate(features, word_map, beam_size=args.beam_size)

    print(f'\nGenerated caption:\n  {caption}\n')

    if args.show_att:
        # Re-run with attention tracking (simplified single-step greedy for viz)
        enc_out = features.view(1, -1, 2048)
        rev_word_map = {v: k for k, v in word_map.items()}
        h, c = decoder.init_hidden_state(enc_out)
        words, alphas = [], []
        word = torch.tensor([word_map['<start>']], device=device)
        for _ in range(50):
            emb = decoder.embedding(word)
            ctx, alpha = decoder.attention(enc_out, h)
            gate = torch.sigmoid(decoder.f_beta(h))
            ctx = gate * ctx
            h, c = decoder.lstm_cell(torch.cat([emb, ctx], dim=1), (h, c))
            scores = decoder.fc(h)
            word = scores.argmax(dim=1)
            w = rev_word_map[word.item()]
            if w == '<end>':
                break
            if w not in ('<start>', '<pad>'):
                words.append(w)
                alphas.append(alpha.squeeze(0).cpu().numpy())
        visualize_attention(raw_img, words, alphas)


if __name__ == '__main__':
    caption_image(parse_args())
