"""Age models (DEX head: K=101 age classes) and helpers that turn logits into age / group / confidence."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def conv_block(c_in, c_out):
    """Conv-BN-ReLU x2 followed by 2x2 max-pooling (halves H and W)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Baseline trained from scratch: 5 conv blocks (32..512 ch) -> GAP -> dropout -> FC(101)."""

    def __init__(self, num_classes=C.NUM_AGE_CLASSES, widths=(32, 64, 128, 256, 512)):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers.append(conv_block(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    """'custom' -> CustomCNN; anything else is a timm CNN name, e.g. 'resnet50', 'convnext_tiny.fb_in22k_ft_in1k'."""
    if arch == "custom":
        return CustomCNN()
    return timm.create_model(arch, pretrained=pretrained, num_classes=C.NUM_AGE_CLASSES, drop_rate=0.2)


def head_params(model: nn.Module):
    """Parameters of the classification head (trained with a higher LR / during warm-up)."""
    if isinstance(model, CustomCNN):
        return list(model.head.parameters())
    return list(model.get_classifier().parameters())


# ---------------------------------------------------------------- DEX outputs
AGES = torch.arange(C.NUM_AGE_CLASSES, dtype=torch.float32)
# M[k, g] = 1 if age k belongs to group g  ->  P(G) = p @ M
GROUP_MATRIX = torch.zeros(C.NUM_AGE_CLASSES, len(C.GROUP_NAMES))
for _g, (_lo, _hi) in enumerate(C.AGE_GROUPS.values()):
    GROUP_MATRIX[_lo:_hi + 1, _g] = 1.0


def dex_outputs(probs: torch.Tensor):
    """probs (B,101) -> expected age (B,), group probabilities (B,4)."""
    age = probs @ AGES.to(probs.device)
    group_p = probs @ GROUP_MATRIX.to(probs.device)
    return age, group_p


def soft_age_targets(ages: torch.Tensor, sigma: float) -> torch.Tensor:
    """Label-distribution learning target: discretised Gaussian N(a, sigma^2) over ages 0..100."""
    k = AGES.to(ages.device).unsqueeze(0)
    t = torch.exp(-0.5 * ((k - ages.float().unsqueeze(1)) / sigma) ** 2)
    return t / t.sum(1, keepdim=True)


def age_loss(logits: torch.Tensor, ages: torch.Tensor, sigma: float = 0.0, l1: float = 0.0) -> torch.Tensor:
    """sigma=0 -> plain cross-entropy (DEX); sigma>0 -> CE with Gaussian soft labels (DLDL).
    l1>0 adds l1*|E[age]-a| (DLDL-v2), which directly optimises the MAE of the expected age."""
    logp = F.log_softmax(logits.float(), 1)
    loss = F.nll_loss(logp, ages) if sigma <= 0 else -(soft_age_targets(ages, sigma) * logp).sum(1).mean()
    if l1 > 0:
        loss = loss + l1 * (logp.exp() @ AGES.to(logp.device) - ages.float()).abs().mean()
    return loss


@torch.no_grad()
def predict_probs(model: nn.Module, x: torch.Tensor, tta: bool = True) -> torch.Tensor:
    """Softmax over 101 ages; with tta, average with the horizontally flipped image."""
    p = model(x).float().softmax(1)
    if tta:
        p = 0.5 * (p + model(torch.flip(x, dims=[3])).float().softmax(1))
    return p
