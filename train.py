import argparse
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

from model import Encoder, DecoderWithAttention
from dataset import CaptionDataset


def parse_args():
    p = argparse.ArgumentParser(description='Train image captioning model')
    p.add_argument('--data_json',   required=True, help='Path to preprocessed dataset JSON')
    p.add_argument('--images_root', required=True, help='Root folder of images')
    p.add_argument('--checkpoint',  default=None,  help='Path to checkpoint to resume from')
    p.add_argument('--epochs',      type=int, default=20)
    p.add_argument('--batch_size',  type=int, default=16,
                   help='Keep at 16 or lower for CPU training')
    p.add_argument('--encoder_lr',  type=float, default=1e-4)
    p.add_argument('--decoder_lr',  type=float, default=4e-4)
    p.add_argument('--alpha_c',     type=float, default=1.0,
                   help='Doubly stochastic attention regularization weight')
    p.add_argument('--embed_dim',   type=int, default=256,
                   help='Reduced from 512 for faster CPU training')
    p.add_argument('--attention_dim', type=int, default=256)
    p.add_argument('--decoder_dim', type=int, default=256)
    p.add_argument('--dropout',     type=float, default=0.5)
    p.add_argument('--workers',     type=int, default=0,
                   help='0 workers avoids multiprocessing issues on Windows')
    p.add_argument('--save_dir',    default='checkpoints')
    return p.parse_args()


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(scores, targets, k=1):
    batch_size = targets.size(0)
    _, ind = scores.topk(k, dim=1, largest=True, sorted=True)
    correct = ind.eq(targets.view(-1, 1).expand_as(ind))
    return correct.view(-1).float().sum() * (100.0 / batch_size)


def train_epoch(encoder, decoder, loader, criterion, enc_opt, dec_opt,
                alpha_c, device, epoch):
    encoder.train()
    decoder.train()

    losses = AverageMeter()
    top5accs = AverageMeter()

    for i, (imgs, caps, caplens) in enumerate(loader):
        imgs = imgs.to(device)
        caps = caps.to(device)
        caplens = caplens.to(device)

        features = encoder(imgs)
        predictions, sorted_caps, decode_lengths, alphas, _ = decoder(features, caps, caplens)

        targets = sorted_caps[:, 1:]  # skip <start>
        scores = pack_padded_sequence(predictions, decode_lengths, batch_first=True).data
        targets = pack_padded_sequence(targets,    decode_lengths, batch_first=True).data

        loss = criterion(scores, targets)
        # Doubly stochastic attention regularization
        loss += alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

        dec_opt.zero_grad()
        if enc_opt:
            enc_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
        dec_opt.step()
        if enc_opt:
            enc_opt.step()

        top5 = accuracy(scores, targets, k=5)
        losses.update(loss.item(), sum(decode_lengths))
        top5accs.update(top5, sum(decode_lengths))

        if i % 10 == 0:
            print(f'Epoch [{epoch}] Step [{i}/{len(loader)}]  '
                  f'Loss: {losses.avg:.4f}  Top-5 Acc: {top5accs.avg:.2f}%')

    return losses.avg


@torch.no_grad()
def validate(encoder, decoder, loader, criterion, alpha_c, device, word_map):
    encoder.eval()
    decoder.eval()

    losses = AverageMeter()
    top5accs = AverageMeter()

    for imgs, caps, caplens in loader:
        imgs = imgs.to(device)
        caps = caps.to(device)
        caplens = caplens.to(device)

        features = encoder(imgs)
        predictions, sorted_caps, decode_lengths, alphas, _ = decoder(features, caps, caplens)

        targets = sorted_caps[:, 1:]
        scores_copy = predictions.clone()
        scores = pack_padded_sequence(predictions, decode_lengths, batch_first=True).data
        targets = pack_padded_sequence(targets,    decode_lengths, batch_first=True).data

        loss = criterion(scores, targets)
        loss += alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

        top5 = accuracy(scores, targets, k=5)
        losses.update(loss.item(), sum(decode_lengths))
        top5accs.update(top5, sum(decode_lengths))

    print(f'  Validation  Loss: {losses.avg:.4f}  Top-5 Acc: {top5accs.avg:.2f}%')
    return losses.avg


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    import os
    os.makedirs(args.save_dir, exist_ok=True)

    with open(args.data_json) as f:
        data = json.load(f)
    word_map = data['word_map']
    vocab_size = len(word_map)

    pin = device.type == 'cuda'
    train_loader = DataLoader(
        CaptionDataset(args.data_json, args.images_root, split='train'),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=pin
    )
    val_loader = DataLoader(
        CaptionDataset(args.data_json, args.images_root, split='val'),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=pin
    )

    encoder = Encoder().to(device)
    decoder = DecoderWithAttention(
        attention_dim=args.attention_dim,
        embed_dim=args.embed_dim,
        decoder_dim=args.decoder_dim,
        vocab_size=vocab_size,
        dropout=args.dropout,
    ).to(device)

    start_epoch = 0
    best_val_loss = float('inf')

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        encoder.load_state_dict(ckpt['encoder'])
        decoder.load_state_dict(ckpt['decoder'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        print(f'Resumed from epoch {start_epoch}')

    enc_opt = optim.Adam(
        filter(lambda p: p.requires_grad, encoder.parameters()),
        lr=args.encoder_lr
    )
    dec_opt = optim.Adam(decoder.parameters(), lr=args.decoder_lr)
    criterion = nn.CrossEntropyLoss(ignore_index=word_map['<pad>']).to(device)

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(encoder, decoder, train_loader, criterion,
                                 enc_opt, dec_opt, args.alpha_c, device, epoch)
        val_loss = validate(encoder, decoder, val_loader, criterion,
                            args.alpha_c, device, word_map)

        is_best = val_loss < best_val_loss
        best_val_loss = min(val_loss, best_val_loss)

        ckpt = {
            'epoch': epoch,
            'encoder': encoder.state_dict(),
            'decoder': decoder.state_dict(),
            'enc_opt': enc_opt.state_dict(),
            'dec_opt': dec_opt.state_dict(),
            'best_val_loss': best_val_loss,
            'word_map': word_map,
        }
        path = os.path.join(args.save_dir, f'checkpoint_epoch{epoch}.pt')
        torch.save(ckpt, path)
        if is_best:
            torch.save(ckpt, os.path.join(args.save_dir, 'best.pt'))
            print(f'  New best model saved (val loss {best_val_loss:.4f})')


if __name__ == '__main__':
    main()
