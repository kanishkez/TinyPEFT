class BitFit:

    def __init__(self, model):
        self.model = model
        self.trainable_count = 0

    def wrap(self):
        for p in self.model.parameters():
            if getattr(p, '_tinypeft_trainable', False):
                continue
            p.requires_grad = False
        for name, param in self.model.named_parameters():
            if getattr(param, '_tinypeft_trainable', False):
                continue
            if name.endswith('bias') or name.split('.')[-1] == 'bias':
                param.requires_grad = True
                self.trainable_count += 1
        if self.trainable_count == 0:
            import warnings
            warnings.warn('BitFit: No bias terms re-enabled. Model may lack bias parameters or they were already trainable.', UserWarning)

    def parameters(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                yield p

def inject_bitfit(model):
    peft = BitFit(model)
    return model, peft