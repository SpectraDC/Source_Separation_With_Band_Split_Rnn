# ema.py (Kopyalayıp Yapıştırmaya Hazır Tam Sürüm)

import torch

class EMA:
    """
    Exponential Moving Average (EMA) için yardımcı sınıf.
    Model ağırlıklarının hareketli ortalamasını tutar.
    
    Kullanım:
    1. ema = EMA(model, decay=0.999)
    2. Her training adımından sonra: ema.update()
    3. Değerlendirmeden önce: ema.apply_shadow()
    4. Değerlendirmeden sonra: ema.restore()
    """
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()

    @torch.no_grad()
    def register(self):
        """Modelin parametrelerinin bir kopyasını oluşturur."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self):
        """Her training adımından sonra çağrılır. Gölge ağırlıkları günceller."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    @torch.no_grad()
    def apply_shadow(self):
        """EMA ağırlıklarını (gölge) ana modele uygular."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self):
        """Orijinal model ağırlıklarını geri yükler."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data.copy_(self.backup[name])
        self.backup = {}
        
    def state_dict(self):
        """EMA'nın durumunu (gölge ağırlıkları) kaydetmek için."""
        return self.shadow

    def load_state_dict(self, state_dict):
        """EMA'nın durumunu bir checkpoint'ten yüklemek için."""
        self.shadow = state_dict