import torch
import torch.nn as nn


class _CNNFrameExtractor(nn.Module):
    """Per-frame CNN: (B, T, 1, 28, 28) -> (B, T, hidden)."""

    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(16 * 7 * 7, hidden_size),
        )

    def forward(self, x):
        b, t = x.shape[0], x.shape[1]
        feats = self.net(x.reshape(b * t, *x.shape[2:]))
        return feats.reshape(b, t, -1)


class Seq2SeqTextHead(nn.Module):
    """Shared encoder/decoder machinery: top-layer context repeated for T decoder steps.

    out_vocabs gives the number of classes per output step; a uniform tuple uses one
    shared output head (notebook behaviour), e.g. (13, 13, 13) for 3-char one-hot text.
    A mixed tuple like (2, 256) gives per-step heads (binary answers: sign, byte).
    forward returns (B, T, K) logits in the uniform case, else a list of (B, k) logits.
    """

    def __init__(self, hidden_size, out_vocabs, num_layers=1):
        super().__init__()
        self.out_vocabs = tuple(out_vocabs)
        self.target_len = len(self.out_vocabs)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.uniform_head = len(set(self.out_vocabs)) == 1
        if self.uniform_head:
            self.head = nn.Linear(hidden_size, self.out_vocabs[0])
        else:
            self.heads = nn.ModuleList([nn.Linear(hidden_size, k) for k in self.out_vocabs])
        self.decoder = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size, batch_first=True, num_layers=1
        )

    def _decode(self, h_n):
        context = h_n[-1].unsqueeze(1).repeat(1, self.target_len, 1)
        decoder_out, _ = self.decoder(context)
        if self.uniform_head:
            return self.head(decoder_out)
        return [head(decoder_out[:, t]) for t, head in enumerate(self.heads)]


class Text2TextRNN(Seq2SeqTextHead):
    def __init__(self, input_size=13, out_vocabs=(13, 13, 13), hidden_size=256, num_layers=1):
        super().__init__(hidden_size, out_vocabs, num_layers)
        self.encoder = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, batch_first=True, num_layers=num_layers
        )

    def forward(self, x):
        _, (h_n, _) = self.encoder(x)
        return self._decode(h_n)

    def encode(self, x):
        """Final encoder hidden states, one per layer: (num_layers, B, hidden)."""
        _, (h_n, _) = self.encoder(x)
        return h_n


class Image2TextRNN(Seq2SeqTextHead):
    def __init__(self, out_vocabs=(13, 13, 13), hidden_size=256, num_layers=1, feature_extr="linear"):
        super().__init__(hidden_size, out_vocabs, num_layers)
        if feature_extr == "linear":
            self.feature_extractor = nn.Sequential(
                nn.Flatten(start_dim=2),
                nn.Linear(28 * 28, 512),
                nn.ReLU(),
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, hidden_size),
            )
        elif feature_extr == "cnn":
            self.feature_extractor = _CNNFrameExtractor(hidden_size)
        else:
            raise ValueError(f"Unknown feature extractor: {feature_extr}")
        self.feature_extr = feature_extr
        self.encoder = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size, batch_first=True, num_layers=num_layers
        )

    def forward(self, x):
        if x.ndim == 4:
            x = x.unsqueeze(2)
        feats = self.feature_extractor(x)
        _, (h_n, _) = self.encoder(feats)
        return self._decode(h_n)

    def encode(self, x):
        if x.ndim == 4:
            x = x.unsqueeze(2)
        feats = self.feature_extractor(x)
        _, (h_n, _) = self.encoder(feats)
        return h_n


class Text2ImageRNN(nn.Module):
    """Text -> 3 answer-digit images (28x28). forward returns logits; use predict() for [0,1] images."""

    def __init__(self, input_size=13, hidden_size=256, num_layers=1, filters=64, target_len=3):
        super().__init__()
        self.filters = filters
        self.target_len = target_len
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.encoder = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, batch_first=True, num_layers=num_layers
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size, batch_first=True, num_layers=1
        )
        reduce_channels_to = max(1, filters // 2)
        self.deconv = nn.Sequential(
            nn.Linear(hidden_size, filters * 7 * 7),
            nn.ReLU(),
        )
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(filters, filters, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(filters, reduce_channels_to, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(reduce_channels_to, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        _, (h_n, _) = self.encoder(x)
        context = h_n[-1].unsqueeze(1).repeat(1, self.target_len, 1)
        decoder_out, _ = self.decoder(context)
        b, t, _ = decoder_out.shape
        feats = self.deconv(decoder_out).reshape(b * t, self.filters, 7, 7)
        logits = self.conv(feats).reshape(b, t, 28, 28)
        return logits

    def predict(self, x):
        return torch.sigmoid(self.forward(x))

    def encode(self, x):
        _, (h_n, _) = self.encoder(x)
        return h_n
