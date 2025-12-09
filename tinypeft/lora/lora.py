import torch
import torch.nn as nn
import torch.nn.functional as F
from ..utils.utils import match_target_modules, get_parent_module
from ..utils.introspect import get_trainable_modules, get_module_input_output_dims, get_device, get_dtype

class LoRALayer(nn.Module):
    def __init__(self, base, r: int, alpha: float, dropout: float=0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = alpha / max(1, r)
        self.dropout = dropout
        
        in_dim, out_dim = get_module_input_output_dims(base)
        
        if in_dim is None or out_dim is None:
            raise ValueError(f"Could not determine dimensions for {type(base).__name__}")
        
        device = get_device(base)
        dtype = get_dtype(base)
        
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

    def load_state_dict(self, sd, strict=True):
        if 'A' in sd and 'B' in sd and (getattr(self, 'A', None) is not None):
            self.A.data.copy_(sd['A'].to(self.A.device))
            self.B.data.copy_(sd['B'].to(self.B.device))

class LoRA:
    def __init__(self, model, r, alpha, target_modules=None, match_mode='contains', dropout=0.0):
        self.model = model
        self.lora_layers = []
        
        if target_modules is None:
            target_modules = ['q_proj', 'v_proj', 'k_proj', 'o_proj', 'c_attn', 'c_proj', 'linear', 'fc']
        
        exclude = ['norm', 'dropout', 'embed']
        trainable_modules = get_trainable_modules(model, exclude_patterns=exclude)
        
        for name, module in trainable_modules:
            if match_target_modules(name, target_modules, mode=match_mode):
                try:
                    in_dim, out_dim = get_module_input_output_dims(module)
                    if in_dim is None or out_dim is None:
                        continue
                    
                    parent, attr = get_parent_module(self.model, name)
                    lora_layer = LoRALayer(module, r, alpha, dropout=dropout)
                    setattr(parent, attr, lora_layer)
                    self.lora_layers.append(lora_layer)
                except Exception:
                    continue

    def parameters(self):
        for layer in self.lora_layers:
            if hasattr(layer, 'A') and layer.A is not None:
                yield layer.A
            if hasattr(layer, 'B') and layer.B is not None:
                yield layer.B

def inject_lora(model, r=8, alpha=16, target_modules=None, match_mode='contains', dropout=0.0):
    if target_modules is None:
        target_modules = ['q_proj', 'v_proj', 'k_proj', 'o_proj', 'c_attn', 'c_proj', 'linear', 'fc']
    
    peft = LoRA(model, r, alpha, target_modules, match_mode, dropout=dropout)
    return model, peft