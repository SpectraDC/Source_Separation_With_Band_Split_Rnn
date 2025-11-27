import torch
import torch.nn.functional as F

def predict_full_track_overlap(model, audio, device, segment_samples=176400, hop_samples=88200):
    """
    Overlap-add inference for full-length waveform.
    - segment_samples: segment length (in samples), e.g., 8 * 22050
    - hop_samples: overlap hop (e.g., 4 * 22050 for 50% overlap)
    """
    model.eval()
    audio = audio.to(device)
    total_len = audio.shape[-1]
    num_sources = model.num_sources
    source_estimate = torch.zeros(num_sources, total_len, device=device)
    overlap_count = torch.zeros(total_len, device=device)

    for start in range(0, total_len, hop_samples):
        end = min(start + segment_samples, total_len)
        segment = audio[..., start:end]

        if segment.shape[-1] < segment_samples:
            pad_size = segment_samples - segment.shape[-1]
            segment = F.pad(segment, (0, pad_size))

        with torch.no_grad():
            pred = model(segment.unsqueeze(0))['wav'] # [1, S, T]
        pred = pred[0, :, :end - start]  # [S, T']

        source_estimate[:, start:start + pred.shape[-1]] += pred
        overlap_count[start:start + pred.shape[-1]] += 1

    overlap_count = overlap_count.clamp(min=1e-6)
    source_estimate = source_estimate / overlap_count.unsqueeze(0)

    return source_estimate  # [S, T]
