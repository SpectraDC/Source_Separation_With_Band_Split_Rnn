# logging_utils.py
import torch, librosa, numpy as np, matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
import torchvision.transforms.functional as TF

def plot_spectrogram_to_image(spec: torch.Tensor, sr: int = 44100) -> torch.Tensor:
    spec_np = spec.cpu().detach().numpy()
    fig, ax = plt.subplots(1, 1); fig.subplots_adjust(left=0, right=1, bottom=0, top=1); ax.axis("off")
    db_spec = librosa.amplitude_to_db(np.abs(spec_np), ref=np.max)
    librosa.display.specshow(db_spec, sr=sr, ax=ax, y_axis='log', x_axis='time')
    buf = BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0); buf.seek(0)
    image = Image.open(buf); plt.close(fig)
    return TF.to_tensor(image)