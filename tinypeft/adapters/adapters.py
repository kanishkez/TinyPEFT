import torch.nn as nn
from ..utils.utils import match_target_modules, get_parent_module

class Adapter(nn.Module):

    def __init__(self, hidden_dim, bottleneck):
        super().__init__()
        self.down = nn.Linear(hidden_dim, bottleneck)
        self.up = nn.Linear(bottleneck, hidden_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(nn.functional.relu(self.down(x)))

class AdapterWrapper(nn.Module):

    def __init__(self, orig_linear, adapter):
        super().__init__()
        self.orig = orig_linear
        self.adapter = adapter

    def forward(self, x):
        out = self.orig(x)
        return self.adapter(out)

class Adapters:

    def __init__(self, model, bottleneck, target_modules, match_mode='contains'):
        self.model = model
        self.adapters = []
        for name, module in list(self.model.named_modules()):
            if isinstance(module, nn.Linear) and match_target_modules(name, target_modules, mode=match_mode):
                parent, attr = get_parent_module(self.model, name)
                adapter = Adapter(module.out_features, bottleneck)
                adapter_linear = AdapterWrapper(module, adapter)
                setattr(parent, attr, adapter_linear)
                self.adapters.append(adapter)

    def parameters(self):
        for adapter in self.adapters:
            yield from adapter.parameters()

def inject_adapter(model, bottleneck=64, target_modules=None, match_mode='contains'):
    target_modules = target_modules or ['mlp', 'fc1', 'intermediate', 'dense_h_to_4h']
    peft = Adapters(model, bottleneck, target_modules, match_mode)
    return (model, peft)