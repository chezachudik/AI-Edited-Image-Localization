"""Model factory: build_model(cfg)."""

from src.models.net import Net


def build_model(model_cfg: dict, pretrained: bool | None = None) -> Net:
    """Build the network from the `model` config section; `pretrained=False` never downloads weights."""
    return Net(model_cfg, model_cfg["pretrained"] if pretrained is None else pretrained)
