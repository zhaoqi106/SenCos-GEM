"""
This is an implementation of sequence VAE from:
https://github.com/molecularsets/moses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    """The sequence VAE model

    Args:
        vocab: the vocab object.
        model_config: the json files of model parameters.
    """
    def __init__(self, vocab, model_config):
        super(VAE, self).__init__()

        self.config = model_config
        self.vocabulary = vocab
        # Special symbols
        for ss in ('bos', 'eos', 'unk', 'pad'):
            setattr(self, ss, getattr(vocab, ss))

        # Word embeddings layer
        n_vocab, d_emb = len(vocab), vocab.vectors.shape[1]
        self.x_emb = nn.Embedding(n_vocab, d_emb, padding_idx=self.pad)
        self.x_emb.weight.data.copy_(torch.tensor(vocab.vectors))
        if self.config['freeze_embeddings']:
            self.x_emb.weight.requires_grad = False

        # encoder
        self.encoder_rnn = nn.GRU(
            d_emb,
            self.config['q_d_h'],
            num_layers=self.config['q_n_layers'],
            dropout=self.config['q_dropout'] if self.config['q_n_layers'] > 1 else 0,
            bidirectional=self.config['q_bidir'],
            batch_first=True
        )

        q_d_last = self.config['q_d_h'] * (2 if self.config['q_bidir'] else 1)
        self.q_mu = nn.Linear(q_d_last, self.config['d_z'])
        self.q_logvar = nn.Linear(q_d_last, self.config['d_z'])

        # decoder
        self.decoder_rnn = nn.GRU(
            d_emb + self.config['d_z'],
            self.config['d_d_h'],
            num_layers=self.config['d_n_layers'],
            dropout=self.config['d_dropout'] if self.config['d_n_layers'] > 1 else 0,
            batch_first=True
        )
        self.decoder_lat = nn.Linear(self.config['d_z'], self.config['d_d_h'])
        self.decoder_fc = nn.Linear(self.config['d_d_h'], n_vocab)

    def forward(self, x):
        """
        Model forward
        """
        # Encoder: x -> z, kl_loss
        z, kl_loss, _ = self.forward_encoder(x)
        # Decoder: x, z -> recon_loss
        recon_loss = self.forward_decoder(x, z)
        return kl_loss, recon_loss

    def forward_encoder(self, x):
        """
        encoder
        """
        data = x[0]
        data_length = x[1]

        # embedding
        embedding_data = self.x_emb(data)

        # GRU encoder
        packed_input = torch.nn.utils.rnn.pack_padded_sequence(embedding_data, data_length.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.encoder_rnn(packed_input)
        if self.config['q_bidir']:
            h = h.view(self.encoder_rnn.num_layers, 2, data[0].shape[0], -1)[-1]
            h = torch.cat([h[0], h[1]], dim=-1)
        else:
            h = h[-1]

        mu, logvar = self.q_mu(h), self.q_logvar(h)
        eps = torch.randn_like(mu)
        z = mu + (logvar / 2).exp() * eps

        kl_loss = 0.5 * (logvar.exp() + mu ** 2 - 1 - logvar).sum(1).mean()
        return z, kl_loss, mu

    def forward_decoder(self, x, z):
        """
        decoder
        """
        data = x[0]
        data_length = x[1]

        embedding_data = self.x_emb(data)

        z_0 = z.unsqueeze(1).expand(-1, embedding_data.size(1), -1)
        x_input = torch.cat([embedding_data, z_0], dim=-1)

        h_0 = self.decoder_lat(z).unsqueeze(0).expand(self.decoder_rnn.num_layers, -1, -1)
        packed_input = torch.nn.utils.rnn.pack_padded_sequence(x_input, data_length.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.decoder_rnn(packed_input, h_0)
        output, _ = torch.nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        y = self.decoder_fc(output)

        recon_loss = F.cross_entropy(y[:, :-1].reshape(-1, y.shape[-1]), data[:, 1:].reshape(-1), ignore_index=self.pad)
        return recon_loss

    def sample_z_prior(self, n_batch):
        """Sampling z ~ p(z) = N(0, I)

        Args:
            n_batch: number of batches

        Returns:
            (n_batch, d_z) of floats, sample of latent z
        """
        return torch.randn([n_batch, self.q_mu.weight.shape[1]])

    def tensor2string(self, tensor):
        """
        convert tensor values to sequence string
        """
        ids = tensor.cpu().numpy().tolist()
        string = self.vocabulary.ids2string(ids, rem_bos=True, rem_eos=True)
        return string

    def sample(self, n_batch, max_len=100, z=None, temp=1.0):
        """Generating n_batch samples in eval mode (z could be not on same device)

        Args:
            n_batch: number of sentences to generate
            max_len: max len of samples
            z: (n_batch, d_z) of floats, latent vector z or None
            temp: temperature of softmax

        Returns:
            list of tensors of strings, samples sequence x
        """
        if z is None:
            z = self.sample_z_prior(n_batch)
        z_0 = z.unsqueeze(1)

        # Initial values
        h = self.decoder_lat(z).unsqueeze(0).expand(self.decoder_rnn.num_layers, -1, -1)

        w = torch.full((n_batch,), self.bos, dtype=torch.long)
        x = torch.full((n_batch, max_len), self.pad, dtype=torch.long)
        x[:, 0] = self.bos

        end_pads = torch.full((n_batch,), max_len, dtype=torch.long)
        eos_mask = torch.zeros(n_batch, dtype=torch.bool)

        # Generating cycle
        for i in range(1, max_len):
            x_emb = self.x_emb(w).unsqueeze(1)
            x_input = torch.cat([x_emb, z_0], dim=-1)

            o, h = self.decoder_rnn(x_input, h)
            y = F.softmax(self.decoder_fc(o.squeeze(1)) / temp, dim=-1)
            w = torch.multinomial(y, 1)[:, 0]

            x[~eos_mask, i] = w[~eos_mask]
            i_eos_mask = ~eos_mask & (w == self.eos)
            end_pads[i_eos_mask] = i + 1
            eos_mask = eos_mask | i_eos_mask

        new_x = [x[i, :end_pads[i]] for i in range(x.shape[0])]
        return [self.tensor2string(i_x) for i_x in new_x]
