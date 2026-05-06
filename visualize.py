import os
import json
import random
import textwrap
import matplotlib.pyplot as plt
from PIL import Image

DATA_JSON  = "data/dataset.json"
IMAGE_PATH = "flickr8k/Images"

with open(DATA_JSON) as f:
    data = json.load(f)

word_map     = data['word_map']
rev_word_map = {v: k for k, v in word_map.items()}
images       = [img for img in data['images'] if img['split'] == 'train']

# Pick 6 random images
samples = random.sample(images, 6)

fig, axes = plt.subplots(2, 3, figsize=(18, 13))
fig.suptitle('Flickr8k Sample Images and Captions', fontsize=18, y=1.01)

for ax, item in zip(axes.flatten(), samples):
    img = Image.open(os.path.join(IMAGE_PATH, os.path.basename(item['file_path'])))
    ax.imshow(img)
    ax.axis('off')

    encoded = item['captions'][0]
    caption = ' '.join(
        rev_word_map[i] for i in encoded
        if rev_word_map[i] not in ('<start>', '<end>', '<pad>')
    )
    wrapped = textwrap.fill(caption, width=40)
    ax.text(0.5, -0.03, wrapped, transform=ax.transAxes,
            fontsize=9, ha='center', va='top', linespacing=1.4)

plt.tight_layout(pad=2.5, h_pad=5.0, w_pad=2.0)
plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
print('Saved to sample_images.png')
plt.show()
