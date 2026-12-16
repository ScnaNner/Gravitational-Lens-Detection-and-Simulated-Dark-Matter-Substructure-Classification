from __future__ import annotations

import pytest
import torch

from src.models.cnn_models import build_cnn
from src.models.losses import FocalLoss, build_loss


@pytest.mark.parametrize("model_name", ["resnet18", "densenet121"])
@pytest.mark.parametrize(
    ("in_channels", "height", "width", "num_classes"),
    [
        (3, 101, 101, 2),
        (1, 64, 64, 3),
    ],
)
def test_cnn_forward_and_backward_shapes(
    model_name: str,
    in_channels: int,
    height: int,
    width: int,
    num_classes: int,
) -> None:
    model = build_cnn(
        model_name=model_name,
        in_channels=in_channels,
        num_classes=num_classes,
        pretrained=False,
    )
    x = torch.randn(2, in_channels, height, width, dtype=torch.float32)
    y = torch.randint(0, num_classes, (2,), dtype=torch.long)

    logits = model(x)
    assert logits.shape == (2, num_classes)
    assert torch.isfinite(logits).all()

    loss_fn = build_loss("cross_entropy" if model_name == "resnet18" else "focal")
    loss = loss_fn(logits, y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()


def test_focal_loss_downweights_easy_examples() -> None:
    fl = FocalLoss(gamma=2.0)
    ce = build_loss("cross_entropy")

    easy_logits = torch.tensor([[6.0, -6.0], [-6.0, 6.0]], dtype=torch.float32)
    hard_logits = torch.tensor([[0.1, 0.2], [0.2, 0.1]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)

    easy_fl = fl(easy_logits, targets)
    easy_ce = ce(easy_logits, targets)
    hard_fl = fl(hard_logits, targets)

    assert easy_fl < easy_ce
    assert easy_fl < hard_fl
    assert torch.isfinite(easy_fl) and torch.isfinite(hard_fl)


def test_cgan_generator_discriminator_and_fid() -> None:
    from src.models.cgan import ConditionalDiscriminator, ConditionalGenerator
    from src.utils.metrics import compute_fid_score

    gen = ConditionalGenerator(z_dim=100, num_classes=3, embed_dim=32, base_channels=32)
    disc = ConditionalDiscriminator(num_classes=3, image_size=64, in_channels=1, base_channels=32)

    z = torch.randn(4, 100)
    labels = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    fake = gen(z, labels)
    assert fake.shape == (4, 1, 64, 64)
    assert float(fake.detach().min()) >= -1.0 and float(fake.detach().max()) <= 1.0
    assert torch.isfinite(fake).all()

    logits = disc(fake, labels)
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()

    loss = torch.nn.BCEWithLogitsLoss()(logits, torch.ones(4))
    loss.backward()

    real_batch = torch.rand(8, 1, 64, 64)
    fid_same, _ = compute_fid_score(real_batch, real_batch.clone(), device=torch.device("cpu"), pretrained=False)
    assert fid_same >= 0.0 and fid_same < 1e-3

