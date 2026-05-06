"""
prepare_data.py — convert Flickr8k annotations into the JSON format expected by CaptionDataset.

Download Flickr8k from Kaggle:
    https://www.kaggle.com/datasets/adityajn105/flickr8k

After unzipping you should have:
    flickr8k/
        Images/                  <- 8,091 .jpg files
        captions.txt             <- image,caption pairs (one per line, header row)

Usage:
    python prepare_data.py --data_dir flickr8k --output data/dataset.json
"""
import argparse
import json
import os
import re
import random
from collections import Counter, defaultdict


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', required=True,
                   help='Folder containing Images/ and captions.txt')
    p.add_argument('--output',   default='data/dataset.json')
    p.add_argument('--max_len',  type=int, default=40,
                   help='Max caption length (including <start>/<end>)')
    p.add_argument('--min_freq', type=int, default=5,
                   help='Min word frequency to include in vocabulary')
    p.add_argument('--val_size', type=int, default=1000,
                   help='Number of images held out for validation')
    p.add_argument('--test_size', type=int, default=1000,
                   help='Number of images held out for test')
    p.add_argument('--seed',     type=int, default=42)
    return p.parse_args()


def load_captions(data_dir):
    """
    Parse captions.txt — supports two common formats:
      1. CSV with header:   image,caption
      2. Token file:        image.jpg#N<TAB>caption
    Returns dict: filename -> list of tokenized captions
    """
    caps_path = os.path.join(data_dir, 'captions.txt')
    img_caps = defaultdict(list)

    with open(caps_path, encoding='utf-8') as f:
        lines = f.readlines()

    # Detect format from first non-empty line
    first = lines[0].strip()
    is_csv = ',' in first and '\t' not in first

    for line in lines:
        line = line.strip()
        if not line or line.lower().startswith('image,caption'):
            continue
        if is_csv:
            # "000000001.jpg,A dog runs on the grass"
            parts = line.split(',', 1)
            if len(parts) != 2:
                continue
            fname, caption = parts[0].strip(), parts[1].strip()
        else:
            # "000000001.jpg#0\tA dog runs on the grass"
            parts = line.split('\t', 1)
            if len(parts) != 2:
                continue
            fname = parts[0].split('#')[0].strip()
            caption = parts[1].strip()

        tokens = tokenize(caption)
        if tokens:
            img_caps[fname].append(tokens)

    return img_caps


def split_images(img_caps, val_size, test_size, seed):
    all_images = sorted(img_caps.keys())
    random.seed(seed)
    random.shuffle(all_images)
    test  = set(all_images[:test_size])
    val   = set(all_images[test_size:test_size + val_size])
    train = set(all_images[test_size + val_size:])
    return train, val, test


def build_word_map(img_caps, train_images, min_freq):
    counter = Counter()
    for fname in train_images:
        for cap in img_caps[fname]:
            counter.update(cap)
    words = [w for w, c in counter.items() if c >= min_freq]
    wmap = {'<pad>': 0, '<start>': 1, '<end>': 2, '<unk>': 3}
    for i, w in enumerate(sorted(words), start=4):
        wmap[w] = i
    return wmap


def encode_caps(caps, word_map, max_len):
    unk = word_map['<unk>']
    encoded = []
    for cap in caps:
        seq = ([word_map['<start>']]
               + [word_map.get(w, unk) for w in cap][:max_len - 2]
               + [word_map['<end>']])
        encoded.append(seq)
    return encoded


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    images_dir = os.path.join(args.data_dir, 'Images')
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"Could not find Images/ folder at {images_dir}\n"
            "Make sure --data_dir points to the folder containing Images/ and captions.txt"
        )

    print('Loading captions...')
    img_caps = load_captions(args.data_dir)
    print(f'Found {len(img_caps)} images with captions')

    train_imgs, val_imgs, test_imgs = split_images(
        img_caps, args.val_size, args.test_size, args.seed
    )
    print(f'Split: {len(train_imgs)} train / {len(val_imgs)} val / {len(test_imgs)} test')

    word_map = build_word_map(img_caps, train_imgs, args.min_freq)
    print(f'Vocabulary size: {len(word_map)}')

    records = []
    for split_name, split_set in [('train', train_imgs), ('val', val_imgs), ('test', test_imgs)]:
        for fname in split_set:
            encoded = encode_caps(img_caps[fname], word_map, args.max_len)
            records.append({
                'file_path': fname,
                'captions': encoded,
                'split': split_name,
            })

    out = {'images': records, 'word_map': word_map}
    with open(args.output, 'w') as f:
        json.dump(out, f)
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
