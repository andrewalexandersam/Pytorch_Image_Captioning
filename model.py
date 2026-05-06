import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, encoded_image_size=14):
        super().__init__()
        self.enc_image_size = encoded_image_size

        resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        # Remove the final avg pool and FC layer
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))
        self.fine_tune(fine_tune=True)

    def forward(self, images):
        # images: (batch, 3, H, W)
        features = self.resnet(images)                    # (batch, 2048, H/32, W/32)
        features = self.adaptive_pool(features)           # (batch, 2048, enc_size, enc_size)
        features = features.permute(0, 2, 3, 1)          # (batch, enc_size, enc_size, 2048)
        return features

    def fine_tune(self, fine_tune=True):
        for p in self.resnet.parameters():
            p.requires_grad = False
        # Fine-tune the last two ResNet blocks
        for c in list(self.resnet.children())[5:]:
            for p in c.parameters():
                p.requires_grad = fine_tune


class Attention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, encoder_out, decoder_hidden):
        # encoder_out: (batch, num_pixels, encoder_dim)
        # decoder_hidden: (batch, decoder_dim)
        att1 = self.encoder_att(encoder_out)              # (batch, num_pixels, attention_dim)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)  # (batch, 1, attention_dim)
        att = self.full_att(F.relu(att1 + att2)).squeeze(2)   # (batch, num_pixels)
        alpha = F.softmax(att, dim=1)                    # (batch, num_pixels)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (batch, encoder_dim)
        return context, alpha


class DecoderWithAttention(nn.Module):
    def __init__(self, attention_dim, embed_dim, decoder_dim, vocab_size,
                 encoder_dim=2048, dropout=0.5):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.attention_dim = attention_dim
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size

        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim, bias=True)
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def init_hidden_state(self, encoder_out):
        mean_enc = encoder_out.mean(dim=1)               # (batch, encoder_dim)
        h = self.init_h(mean_enc)                        # (batch, decoder_dim)
        c = self.init_c(mean_enc)
        return h, c

    def forward(self, encoder_out, encoded_captions, caption_lengths):
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        vocab_size = self.vocab_size

        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)  # (batch, num_pixels, enc_dim)
        num_pixels = encoder_out.size(1)

        # Sort by decreasing caption length for pack_padded_sequence
        caption_lengths, sort_ind = caption_lengths.squeeze(1).sort(dim=0, descending=True)
        encoder_out = encoder_out[sort_ind]
        encoded_captions = encoded_captions[sort_ind]

        embeddings = self.embedding(encoded_captions)    # (batch, max_len, embed_dim)
        h, c = self.init_hidden_state(encoder_out)

        decode_lengths = (caption_lengths - 1).tolist()
        max_t = max(decode_lengths)

        predictions = torch.zeros(batch_size, max_t, vocab_size).to(encoder_out.device)
        alphas = torch.zeros(batch_size, max_t, num_pixels).to(encoder_out.device)

        for t in range(max_t):
            batch_t = sum([l > t for l in decode_lengths])
            context, alpha = self.attention(encoder_out[:batch_t], h[:batch_t])
            gate = torch.sigmoid(self.f_beta(h[:batch_t]))
            context = gate * context

            h, c = self.lstm_cell(
                torch.cat([embeddings[:batch_t, t, :], context], dim=1),
                (h[:batch_t], c[:batch_t])
            )
            preds = self.fc(self.dropout(h))             # (batch_t, vocab_size)
            predictions[:batch_t, t, :] = preds
            alphas[:batch_t, t, :] = alpha

        return predictions, encoded_captions, decode_lengths, alphas, sort_ind

    @torch.no_grad()
    def generate(self, encoder_out, word_map, max_steps=50, beam_size=5):
        """Beam search caption generation for a single image."""
        vocab_size = len(word_map)
        rev_word_map = {v: k for k, v in word_map.items()}

        enc = encoder_out.view(1, -1, self.encoder_dim)  # (1, num_pixels, enc_dim)
        enc = enc.expand(beam_size, -1, -1)              # (beam, num_pixels, enc_dim)

        k_prev_words = torch.full((beam_size, 1), word_map['<start>'],
                                   dtype=torch.long, device=encoder_out.device)
        seqs = k_prev_words
        top_k_scores = torch.zeros(beam_size, 1, device=encoder_out.device)

        complete_seqs, complete_scores = [], []

        h, c = self.init_hidden_state(enc)

        step = 1
        while True:
            embeddings = self.embedding(k_prev_words).squeeze(1)  # (beam, embed_dim)
            context, alpha = self.attention(enc, h)
            gate = torch.sigmoid(self.f_beta(h))
            context = gate * context

            h, c = self.lstm_cell(torch.cat([embeddings, context], dim=1), (h, c))
            scores = F.log_softmax(self.fc(h), dim=1)   # (beam, vocab_size)
            scores = top_k_scores.expand_as(scores) + scores

            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(beam_size, dim=0)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(beam_size, dim=0)

            prev_word_inds = torch.div(top_k_words, vocab_size, rounding_mode='floor')
            next_word_inds = top_k_words % vocab_size

            seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)
            incomplete = [i for i, w in enumerate(next_word_inds) if w != word_map['<end>']]
            complete = [i for i, w in enumerate(next_word_inds) if w == word_map['<end>']]

            if complete:
                complete_seqs.extend(seqs[complete].tolist())
                complete_scores.extend(top_k_scores[complete].tolist())

            beam_size -= len(complete)
            if beam_size == 0 or step >= max_steps:
                break

            seqs = seqs[incomplete]
            h = h[prev_word_inds[incomplete]]
            c = c[prev_word_inds[incomplete]]
            enc = enc[prev_word_inds[incomplete]]
            top_k_scores = top_k_scores[incomplete].unsqueeze(1)
            k_prev_words = next_word_inds[incomplete].unsqueeze(1)
            step += 1

        if not complete_seqs:
            complete_seqs = seqs.tolist()
            complete_scores = top_k_scores.view(-1).tolist()

        best = complete_seqs[complete_scores.index(max(complete_scores))]
        caption = [rev_word_map[w] for w in best
                   if w not in {word_map['<start>'], word_map['<end>'], word_map['<pad>']}]
        return ' '.join(caption)
