
import torch.nn as nn

LSTM_DEPTH = 1


class Text2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len
        
        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True, num_layers=LSTM_DEPTH)
        
        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        
        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (1, Batch, hidden_size)
        
        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)
        
        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits




class Image2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length, feature_extr='linear'):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len

        self.feature_extr = feature_extr
        
        # Encode images into compressed representation (256,)
        def feature_extractor():
            if feature_extr == 'linear':
                feature_extractor = nn.Sequential(
                    nn.Flatten(start_dim=2),
                    nn.Linear(28*28, 512), 
                    nn.ReLU(),
                    nn.Linear(512, 512), 
                    nn.ReLU(),
                    nn.Linear(512,hidden_size),
                )
            else:
                feature_extractor = nn.Sequential(
                    nn.Flatten(start_dim=0, end_dim=1),
                    nn.Conv2D(c_i, 8, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Conv2D(8, 16, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Flatten(),
                    nn.Linear(16 * 7 * 7, hidden_size),
                )
            return feature_extractor
        self.feature_extractor = feature_extractor
        self.relu = nn.ReLU()

        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True, num_layers=LSTM_DEPTH)
        
        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        
        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        if x.ndim == 4:
            # handles no c_in, adds 1 in B, C_in, 1, H, W
            x = x.unsqueeze(2)
        compressor = self.feature_extractor()

        _, (h_n, _) = self.encoder(compressor(x)) # h_n: (1, Batch, hidden_size)
        
        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)
        
        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits


class Text2ImageRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length, filters=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len
        self.filters
        
        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True, num_layers=LSTM_DEPTH)
        
        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        
        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

        # Output projection to image
        reduce_channels_to = int(filters//2)
        self.deconv_out = nn.Sequential(
            nn.Linear(hidden_size, filters * 7 * 7),
            nn.ReLU(),
            nn.ConvTranspose2d(filters, filters, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(filters, reduce_channels_to, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2D(reduce_channels_to, 1, kernel_size=3, stride=1, padding=1),
        )
        self.sigm = nn.Sigmoid()

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (1, Batch, hidden_size)
        
        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)
        
        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)

        # Convert to img
        decoder_out = decoder_out.view(-1, self.filters, 7, 7)
        out = self.sigm(self.deconv_out(decoder_out)) # sigm activation to get normalized 0 - 255 pixel vals. 

        return out