import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class CaptionDataset(Dataset):
    """
    Dataset for image captioning.

    Expects a preprocessed JSON file with this structure:
    {
      "images": [
        {
          "file_path": "path/to/image.jpg",
          "captions": [[word_idx, word_idx, ...], ...]   // each caption as word indices
        },
        ...
      ],
      "word_map": {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3, "dog": 4, ...}
    }

    Each __getitem__ returns one (image, caption, caption_length) triple.
    During training, one caption is sampled per image per epoch.
    """

    def __init__(self, data_json, images_root, split='train', captions_per_image=5,
                 transform=None):
        with open(data_json) as f:
            data = json.load(f)

        self.word_map = data['word_map']
        self.images_root = images_root
        self.split = split
        self.captions_per_image = captions_per_image

        # Expand: one entry per caption
        self.image_paths = []
        self.captions = []
        self.caption_lengths = []

        for item in data['images']:
            if item.get('split', split) != split:
                continue
            for cap in item['captions'][:captions_per_image]:
                self.image_paths.append(item['file_path'])
                self.captions.append(cap)
                self.caption_lengths.append(len(cap))

        self.transform = transform or self._default_transform(split)

    @staticmethod
    def _default_transform(split):
        if split == 'train':
            return transforms.Compose([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.images_root, os.path.basename(self.image_paths[idx]))).convert('RGB')
        img = self.transform(img)

        cap = torch.tensor(self.captions[idx], dtype=torch.long)
        cap_len = torch.tensor([self.caption_lengths[idx]], dtype=torch.long)

        # Pad to max caption length in the dataset
        max_len = max(self.caption_lengths)
        padded = torch.zeros(max_len, dtype=torch.long)
        padded[:cap_len] = cap

        return img, padded, cap_len


def build_vocab(captions_list, min_freq=5):
    """
    Build a word map from a list of tokenized captions (list of list of str).
    Returns word_map dict mapping token -> index.
    """
    from collections import Counter
    counter = Counter(w for cap in captions_list for w in cap)
    words = [w for w, c in counter.items() if c >= min_freq]
    word_map = {'<pad>': 0, '<start>': 1, '<end>': 2, '<unk>': 3}
    for i, w in enumerate(sorted(words), start=4):
        word_map[w] = i
    return word_map


def encode_captions(captions_list, word_map, max_len=None):
    """
    Encode list of tokenized captions to index sequences with <start>/<end> tokens.
    """
    unk = word_map['<unk>']
    encoded = []
    for cap in captions_list:
        seq = ([word_map['<start>']]
               + [word_map.get(w, unk) for w in cap]
               + [word_map['<end>']])
        if max_len:
            seq = seq[:max_len]
        encoded.append(seq)
    return encoded
