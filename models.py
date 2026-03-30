import torch.nn as nn
import torch
import torch.nn.functional as F


class ParamMLP(nn.Module):
    """Implements p(Y=4|x) = σ(w^T z + b) where z = B·f(Ax + β).

    Config key: paramb_<d1>_<d2>  (e.g. "paramb_256_128")

    d1 : output size of A  (784 -> d1, β is A's bias)
    d2 : output size of B  (d1 -> d2, no bias)
    """
    def __init__(self, d1: int, d2: int):
        super().__init__()
        self.A = nn.Linear(784, d1, bias=True)   # A·x + β
        self.B = nn.Linear(d1, d2, bias=False)   # B·f(·)
        self.w = nn.Linear(d2, 1, bias=True)    # w^T z + b

    def forward(self, x):
        z1  = self.A(x)               # [N, d1]
        f   = F.relu(z1)              # [N, d1]
        z   = self.B(f)               # [N, d2]
        out = self.w(z).squeeze(-1)   # [N]
        return torch.sigmoid(out).unsqueeze(1)   # [N, 1]


class ParamMLPSoftmax(nn.Module):
    """Q3 variant of ParamMLP: multiclass output (raw logits for CrossEntropyLoss).

    Config key: paramb_<d1>_<d2>_softmax  (e.g. "paramb_256_128_softmax")

    Architecture is identical to ParamMLP except the final layer maps
    d2 -> num_classes and returns raw logits (no sigmoid).
    """
    def __init__(self, d1: int, d2: int, num_classes: int = 10):
        super().__init__()
        self.A = nn.Linear(784, d1, bias=True)         # A·x + β
        self.B = nn.Linear(d1, d2, bias=False)         # B·f(·)
        self.w = nn.Linear(d2, num_classes, bias=True) # logits

    def forward(self, x):
        z1 = self.A(x)        # [N, d1]
        f  = F.relu(z1)       # [N, d1]
        z  = self.B(f)        # [N, d2]
        return self.w(z)      # [N, num_classes]  raw logits


class SkipNormMLP(nn.Module):
    """Q4 model: pre-activation MLP with LayerNorm and skip from raw input x.

    Config key: skipnorm_<d1>_<d2>_softmax  (e.g. "skipnorm_256_784_softmax")

    d2 MUST equal 784 so the skip connection (x → h_out) is dimension-compatible
    without any projection.

    Architecture (multiclass, raw logits for CrossEntropyLoss):

        h1     = ReLU(A · LayerNorm(x))          # [N, d1]  norm before A, then ReLU
        h2     = B · LayerNorm(h1)               # [N, 784] norm before B, no activation

        h_out  = h2 + x                          # [N, 784] skip: raw x added directly

        logits = W · LayerNorm(h_out)            # [N, num_classes]  norm before head
    """
    def __init__(self, d1: int, d2: int, num_classes: int = 10):
        if d2 != 784:
            raise ValueError(f"SkipNormMLP requires d2 == 784 for the skip connection, got d2={d2}")
        super().__init__()
        self.norm1 = nn.LayerNorm(784)
        self.A     = nn.Linear(784, d1, bias=True)

        self.norm2 = nn.LayerNorm(d1)
        self.B     = nn.Linear(d1, d2, bias=True)

        self.norm3 = nn.LayerNorm(d2)
        self.head  = nn.Linear(d2, num_classes, bias=True)

    def forward(self, x):
        h1     = F.relu(self.A(self.norm1(x)))   # LN → A → ReLU  [N, d1]
        h2     = self.B(self.norm2(h1))           # LN → B          [N, 784]
        h_out  = h2 + x                          # skip: x added directly
        return self.head(self.norm3(h_out))       # LN → W          [N, num_classes]


def get_model(name: str = 'linear', num_classes: int = 1) -> nn.Module:
    """Return a model instance by name.

    Hardcoded names
    ---------------
    linear          : Linear(784,1) -> Sigmoid

    Parameterised (d1/d2 vary)
    --------------------------
    paramb_<d1>_<d2>         : ParamMLP with chosen d1/d2  (e.g. "paramb_256_128")
    paramb_<d1>_<d2>_softmax        : ParamMLPSoftmax (multiclass logits, use num_classes in config)
    skipnorm_<d1>_<d2>_softmax      : SkipNormMLP with skip connection + pre-norm LayerNorm (multiclass logits)
    """
    name = name.lower().strip()

    # --- hardcoded simple models ---
    if name == 'linear':
        return nn.Sequential(nn.Linear(784, 1), nn.Sigmoid())

    # --- parameterised ParamMLP family: paramb_<d1>_<d2>[_softmax] ---
    if name.startswith('paramb_'):
        parts = name.split('_')
        if len(parts) == 4 and parts[3] == 'softmax':
            d1, d2 = int(parts[1]), int(parts[2])
            return ParamMLPSoftmax(d1=d1, d2=d2, num_classes=num_classes)
        if len(parts) == 3:
            d1, d2 = int(parts[1]), int(parts[2])
            return ParamMLP(d1=d1, d2=d2)
        raise ValueError(f"ParamMLP key must be 'paramb_<d1>_<d2>' or 'paramb_<d1>_<d2>_softmax', got: '{name}'")

    # --- SkipNormMLP: skipnorm_<d1>_<d2>_softmax ---
    if name.startswith('skipnorm_'):
        parts = name.split('_')
        if len(parts) == 4 and parts[3] == 'softmax':
            d1, d2 = int(parts[1]), int(parts[2])
            return SkipNormMLP(d1=d1, d2=d2, num_classes=num_classes)
        raise ValueError(f"SkipNormMLP key must be 'skipnorm_<d1>_<d2>_softmax', got: '{name}'")

    raise ValueError(
        f"Unknown model: '{name}'. "
        "Supported: linear | paramb_<d1>_<d2> | paramb_<d1>_<d2>_softmax | skipnorm_<d1>_<d2>_softmax"
    )
