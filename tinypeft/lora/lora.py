import torch
import torch.nn as nn
import torch.nn.functional as F
from ..utils.utils import match_target_modules, get_parent_module

class LoRALayer(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float=0.0):
        super().__init__()
        self.base = base
        in_dim = base.in_features
        out_dim = base.out_features
        self.r = r
        self.scaling = alpha / max(1, r)
        self.dropout = dropout
        device = base.weight.device
        dtype = base.weight.dtype
        if r > 0:
            self.A = nn.Parameter(torch.randn(r, in_dim, device=device, dtype=dtype) * 0.01)
            self.B = nn.Parameter(torch.zeros(out_dim, r, device=device, dtype=dtype))
        else:
            self.register_parameter('A', None)
            self.register_parameter('B', None)

    def forward(self, x):
        base_out = self.base(x)
        if self.r <= 0:
            return base_out
        x_dropped = F.dropout(x, p=self.dropout, training=self.training)
        lora_out = x_dropped @ self.A.T @ self.B.T
        return base_out + lora_out * self.scaling

    def state_dict(self):
        sd = {}
        if getattr(self, 'A', None) is not None:
            sd['A'] = self.A.detach().cpu()
            sd['B'] = self.B.detach().cpu()
        return sd

    def load_state_dict(self, sd):
        if 'A' in sd and 'B' in sd and (getattr(self, 'A', None) is not None):
            self.A.data.copy_(sd['A'].to(self.A.device))
            self.B.data.copy_(sd['B'].to(self.B.device))

class LoRA:
    def __init__(self, model, r, alpha, target_modules, match_mode='contains', dropout=0.0):
        self.model = model
        self.lora_layers = []
        for name, module in list(self.model.named_modules()):
            if isinstance(module, nn.Linear) and match_target_modules(name, target_modules, mode=match_mode):
                parent, attr = get_parent_module(self.model, name)
                lora_layer = LoRALayer(module, r, alpha, dropout=dropout)
                setattr(parent, attr, lora_layer)
                self.lora_layers.append(lora_layer)

    def parameters(self):
        any_trainable=False
        for layer in self.lora_layers:
            if layer.r > 0:
                yield layer.A
                yield layer.B
        if not any_trainable:
            for layer in self.lora_layers:
                if hasattr(layer, 'A') and layer.A is not None:
                    yield layer.A
                if hasattr(layer, 'B') and layer.B is not None:
                    yield layer.B

    def state_dict(self):
        return {f'lora_layers.{i}': layer.state_dict() for i, layer in enumerate(self.lora_layers)}

    def load_state_dict(self, sd):
        for i, layer in enumerate(self.lora_layers):
            layer.load_state_dict(sd[f'lora_layers.{i}'])

def inject_lora(model, r=8, alpha=16, target_modules=None, match_mode='contains', dropout=0.0):
    target_modules = target_modules or ['q_proj', 'v_proj', 'k_proj', 'o_proj']
    peft = LoRA(model, r, alpha, target_modules, match_mode, dropout=dropout)
    return model, peft