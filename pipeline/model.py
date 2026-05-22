import torch
import torch.nn as nn
from facenet_pytorch.models.inception_resnet_v1 import InceptionResnetV1


class REPHNS2Model(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int = 256, dropout: float = 0.5,
                 backbone_pretrained: str | None = "vggface2"):
        super().__init__()

        self.backbone = InceptionResnetV1(
            pretrained=backbone_pretrained,
            classify=False,
        )

        self.classifier = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


def _load_checkpoint(checkpoint_path: str, map_location="cpu"):
    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location=map_location)


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def load_model(checkpoint_path: str, num_classes: int = 7, hidden_dim: int = 256, dropout: float = 0.5,
               device: torch.device | str | None = None, strict: bool = False):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = REPHNS2Model(
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
        backbone_pretrained=None,
    ).to(device)

    checkpoint = _load_checkpoint(checkpoint_path, map_location="cpu")
    state = _extract_state_dict(checkpoint)

    if not isinstance(state, dict):
        raise TypeError(f"invalid state_dict:{checkpoint_path}")

    state = {str(k).replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=strict)

    if missing:
        print(f"missing checkpoint keys:{len(missing)}")
    if unexpected:
        print(f"unexpected checkpoint keys:{len(unexpected)}")

    model.to(device)
    model.eval()
    return model
