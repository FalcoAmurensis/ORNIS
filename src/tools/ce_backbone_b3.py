"""Register the matched EfficientNet-B3 extension without changing the frozen CE trainer."""

BACKBONE = "efficientnet_b3"
WEIGHTS_URL = (
    "https://download.pytorch.org/models/efficientnet_b3_rwightman-b3899882.pth"
)
WEIGHTS_SHA256 = "b3899882250c22946d0229d266049fcd133c169233530b36b9ffa7983988362f"


def register_b3():
    """Keep the original architectures intact and use torchvision's EfficientNet student path."""
    from ce_backbone_train import ARCHITECTURES
    from torchvision import models

    if models.EfficientNet_B3_Weights.IMAGENET1K_V1.url != WEIGHTS_URL:
        raise ValueError("EfficientNet-B3 torchvision ImageNet1K V1 weight URL differs")
    previous = ARCHITECTURES.setdefault(BACKBONE, models.efficientnet_b3)
    if previous is not models.efficientnet_b3:
        raise ValueError("A different model is registered for efficientnet_b3")
