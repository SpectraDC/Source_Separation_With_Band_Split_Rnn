# models.py (GroupNorm -> LayerNorm Düzeltmesi ile Nihai Sürüm)

import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm = x.norm(2, dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        return x / (norm + self.eps) * self.weight

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dim_ff=1024, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, embed_dim)
        )
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.mha(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class BandSplitBSRNN(nn.Module):
    def __init__(self, band_bins_dict, n_fft, 
                 feature_dim=128, hidden_dim=256, num_layers=12,
                 use_transformer=False, num_transformer_layers=2):
        super().__init__()
        self.band_bins_dict = band_bins_dict
        self.num_sources = len(band_bins_dict)
        self.feature_dim = feature_dim
        self.use_transformer = use_transformer
        self.num_layers = num_layers

        self.n_fft = n_fft
        self.win_length = self.n_fft
        self.hop_length = n_fft // 4

        self.band_fc_layers = nn.ModuleDict()
        self.mask_mlps = nn.ModuleDict()

        for source, band_bins in band_bins_dict.items():
            self.band_fc_layers[source] = nn.ModuleList([
                nn.Sequential(
                    RMSNorm((end - start) * 2),
                    nn.Linear((end - start) * 2, feature_dim)
                ) for start, end in band_bins
            ])
            self.mask_mlps[source] = nn.ModuleList([
                nn.Sequential(
                    RMSNorm(feature_dim),
                    nn.Linear(feature_dim, 512), 
                    nn.Tanh(),
                    nn.Linear(512, (end - start) * 2 * 2),
                    nn.GLU(dim=-1)
                ) for start, end in band_bins
            ])

        # --- DÜZELTME: GroupNorm -> LayerNorm ---
        # Zaman ekseni
        self.sequence_norms = nn.ModuleList([nn.LayerNorm(feature_dim) for _ in range(num_layers)])
        self.sequence_rnns = nn.ModuleList([nn.LSTM(feature_dim, hidden_dim, batch_first=True, bidirectional=True) for _ in range(num_layers)])
        self.sequence_projs = nn.ModuleList([nn.Linear(hidden_dim * 2, feature_dim) for _ in range(num_layers)])

        # Bant ekseni
        self.band_norms = nn.ModuleList([nn.LayerNorm(feature_dim) for _ in range(num_layers)])
        self.band_rnns = nn.ModuleList([nn.LSTM(feature_dim, hidden_dim, batch_first=True, bidirectional=True) for _ in range(num_layers)])
        self.band_projs = nn.ModuleList([nn.Linear(hidden_dim * 2, feature_dim) for _ in range(num_layers)])
        # --- DÜZELTME BİTTİ ---
        
        if self.use_transformer:
            self.transformer_sequence = nn.Sequential(
                *[TransformerBlock(embed_dim=feature_dim) for _ in range(num_transformer_layers)]
            )
        
        self.out_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, x, return_masks=False):
        # ... (forward metodunun başındaki input hazırlığı aynı) ...
        if x.dim() == 3 and x.shape[1] == 2:
            x = x.mean(dim=1)
        elif x.dim() == 1:
            x = x.unsqueeze(0)
        
        if x.dim() == 3:
            x = x.squeeze(1)

        original_x = x
        B = x.size(0)
        device = x.device
        window = torch.hann_window(self.win_length, device=device)

        X_original = torch.stft(original_x, n_fft=self.n_fft, hop_length=self.hop_length,
                                win_length=self.win_length, window=window, return_complex=True)

        mean = X_original.real.mean(dim=(1, 2), keepdim=True)
        std = X_original.real.std(dim=(1, 2), keepdim=True)
        X_normalized = (X_original - mean) / (std + 1e-8)

        X_for_model = X_normalized.transpose(1, 2)

        wav_outputs, spec_outputs, mask_outputs = [], [], []

        for source, band_bins in self.band_bins_dict.items():
            band_features = []
            for i, (start, end) in enumerate(band_bins):
                band = X_for_model[:, :, start:end]
                real_imag = torch.cat([band.real, band.imag], dim=-1)
                z = self.band_fc_layers[source][i](real_imag)
                band_features.append(z.unsqueeze(2))

            Z = torch.cat(band_features, dim=2)
            
            for i in range(self.num_layers):
                # --- Zaman Ekseni ---
                res_seq = Z
                # [B, T, K, D] -> [B*K, T, D]
                Z_seq = Z.permute(0, 2, 1, 3).reshape(-1, Z.shape[1], self.feature_dim)
                # --- DÜZELTME: GroupNorm çağrısı -> LayerNorm çağrısı ---
                Z_seq = self.sequence_norms[i](Z_seq)
                out_seq, _ = self.sequence_rnns[i](Z_seq)
                out_seq = self.sequence_projs[i](out_seq)
                # [B*K, T, D] -> [B, T, K, D]
                Z = res_seq + out_seq.reshape(Z.shape[0], Z.shape[2], Z.shape[1], self.feature_dim).permute(0, 2, 1, 3)

                # --- Bant Ekseni ---
                res_band = Z
                # [B, T, K, D] -> [B*T, K, D]
                Z_band = Z.reshape(-1, Z.shape[2], self.feature_dim)
                # --- DÜZELTME: GroupNorm çağrısı -> LayerNorm çağrısı ---
                Z_band = self.band_norms[i](Z_band)
                out_band, _ = self.band_rnns[i](Z_band)
                out_band = self.band_projs[i](out_band)
                # [B*T, K, D] -> [B, T, K, D]
                Z = res_band + out_band.reshape(Z.shape[0], Z.shape[1], Z.shape[2], self.feature_dim)
            
            if self.use_transformer:
                BZ, T, K, D = Z.shape
                Z = Z.reshape(BZ * T, K, D)
                Z = self.transformer_sequence(Z)
                Z = Z.reshape(BZ, T, K, D)

            Z_out = self.out_proj(Z)

            real_masks, imag_masks = [], []
            for i, (start, end) in enumerate(band_bins):
                out = self.mask_mlps[source][i](Z_out[:, :, i, :])
                out = out.view(B, -1, 2, end - start)
                real_masks.append(out[:, :, 0, :])
                imag_masks.append(out[:, :, 1, :])

            real_masks = torch.cat(real_masks, dim=-1)
            imag_masks = torch.cat(imag_masks, dim=-1)
            mask_complex = torch.complex(real_masks, imag_masks)

            mask_outputs.append(mask_complex.unsqueeze(1))
            masked = mask_complex * X_original.transpose(1, 2)
            spec_outputs.append(masked.transpose(1, 2).unsqueeze(1))

            wav = torch.istft(masked.transpose(1, 2), n_fft=self.n_fft, hop_length=self.hop_length,
                              win_length=self.win_length, window=window, length=original_x.shape[-1])
            wav_outputs.append(wav.unsqueeze(1))

        output_dict = {
            'wav': torch.cat(wav_outputs, dim=1),
            'spec': torch.cat(spec_outputs, dim=1)
        }
        if return_masks:
            output_dict['masks'] = torch.cat(mask_outputs, dim=1)
        return output_dict