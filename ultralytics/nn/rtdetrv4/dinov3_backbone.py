from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn


def load_lightly_vit(name, weights=None, load_weights=True):
    """Use the pinned wrapper API for both teachers and the existing frozen DINOv3 backbone."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("lightly-train")
    except PackageNotFoundError:
        installed = "missing"
    if installed != "0.17.0":
        raise ImportError(
            f"DINOv3 requires lightly-train==0.17.0 (found {installed}). "
            'Run python -m pip install -e ".[dinov3]" from the project root.'
        )
    if not str(name).startswith("dinov3/vit"):
        raise ValueError(f"Expected a LightlyTrain DINOv3 ViT, e.g. dinov3/vitb16, received {name!r}.")
    from lightly_train._models.package_helpers import get_wrapped_model

    model_args = None
    if weights is not None:
        path = Path(weights).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Local DINOv3 ViT weights not found: {path}")
        model_args = {"weights": str(path.resolve())}
    return get_wrapped_model(model=str(name), num_input_channels=3, model_args=model_args, load_weights=load_weights)


class LightlyDINOv3Backbone(nn.Module):
    """Frozen LightlyTrain DINOv3 ViT with a trainable three-scale detection adapter.

    The DINOv3 encoder is loaded through LightlyTrain and remains frozen in evaluation mode. LightlyTrain's spatial
    prior and feature projection layers remain trainable and produce P3/P4/P5 feature maps at strides 8, 16, and 32.

    Args:
        model_name (str): LightlyTrain DINOv3 ViT name.
        out_channels (int): Output channels for each pyramid level.
        interaction_indexes (Sequence[int] | None): Transformer blocks used for P3/P4/P5. Defaults are selected from
            the encoder depth and width.
        conv_inplane (int | None): Width of LightlyTrain's spatial-prior stem. By default it scales with the ViT width.
        weights (str | Path | None): Optional exported LightlyTrain backbone checkpoint.
        load_weights (bool): Load the model's pretrained weights when ``weights`` is not provided.
    """

    _DEFAULT_INTERACTIONS = {
        (12, 192): (3, 7, 11),
        (12, 384): (5, 8, 11),
        (12, 768): (5, 8, 11),
        (24, 1024): (11, 17, 23),
        (32, 1280): (15, 23, 31),
        (40, 4096): (19, 29, 39),
    }
    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model_name: str = "dinov3/vitb16",
        out_channels: int = 256,
        interaction_indexes: Sequence[int] | None = None,
        conv_inplane: int | None = None,
        weights: str | Path | None = None,
        load_weights: bool = True,
    ) -> None:
        super().__init__()
        if not str(model_name).startswith("dinov3/"):
            raise ValueError(f"Expected a LightlyTrain 'dinov3/<model>' name, but received {model_name!r}.")
        if int(out_channels) <= 0:
            raise ValueError(f"out_channels must be positive, but received {out_channels}.")
        if weights is not None and not load_weights:
            raise ValueError("weights requires load_weights=True.")

        wrapped_model = load_lightly_vit(model_name, weights, bool(load_weights))
        from lightly_train._task_models.ltdetr_object_detection.dino_vit_wrapper import DINOSTAs

        required_api = ("feature_dim", "patch_size", "multiscale_feature_dims", "forward_multiscale_features")
        missing = [name for name in required_api if not hasattr(wrapped_model, name)]
        if missing:
            raise TypeError(
                f"{model_name!r} is not a LightlyTrain DINOv3 ViT dense-feature model; missing {', '.join(missing)}."
            )

        feature_dim = int(wrapped_model.feature_dim())
        patch_size = int(wrapped_model.patch_size())
        feature_dims = list(wrapped_model.multiscale_feature_dims())
        if patch_size != 16:
            raise ValueError(
                f"RT-DETRv4 expects P3/P4/P5 strides 8/16/32, so the DINOv3 patch size must be 16, not {patch_size}."
            )
        interactions = tuple(
            int(index)
            for index in (
                interaction_indexes
                if interaction_indexes is not None
                else self._DEFAULT_INTERACTIONS.get(
                    (len(feature_dims), feature_dim), self._even_interactions(feature_dims)
                )
            )
        )
        if len(interactions) != 3 or any(index < 0 or index >= len(feature_dims) for index in interactions):
            raise ValueError(
                f"interaction_indexes must contain three valid block indices for a {len(feature_dims)}-block model, "
                f"but received {interactions}."
            )
        if tuple(sorted(interactions)) != interactions:
            raise ValueError(f"interaction_indexes must be ordered from shallow to deep, but received {interactions}.")

        conv_inplane = int(conv_inplane) if conv_inplane is not None else max(16, min(64, feature_dim // 12))
        if conv_inplane <= 0:
            raise ValueError(f"conv_inplane must be positive, but received {conv_inplane}.")

        self.model_name = str(model_name)
        self.out_channels = (int(out_channels),) * 3
        self.interaction_indexes = interactions
        self.feature_dim = feature_dim
        self.patch_size = patch_size
        self.pyramid = DINOSTAs(
            model_wrapper=wrapped_model,
            interaction_indexes=list(interactions),
            finetune=False,
            use_sta=True,
            conv_inplane=conv_inplane,
            hidden_dim=int(out_channels),
            project_features=True,
            resize_features=True,
        )
        self.register_buffer("mean", torch.tensor(self._IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self._IMAGENET_STD).view(1, 3, 1, 1))
        self._freeze_encoder()

    @staticmethod
    def _even_interactions(feature_dims: Sequence[int]) -> tuple[int, int, int]:
        """Select middle, three-quarter, and final blocks for an unlisted ViT layout."""
        depth = len(feature_dims)
        if depth < 3:
            raise ValueError(f"DINOv3 must expose at least three transformer blocks, but received {depth}.")
        return depth // 2 - 1, 3 * depth // 4 - 1, depth - 1

    @property
    def encoder(self) -> nn.Module:
        """Return the wrapped DINOv3 encoder owned by LightlyTrain's feature pyramid."""
        return self.pyramid._model_wrapper

    def _freeze_encoder(self) -> None:
        """Keep only the pretrained DINOv3 encoder frozen; the spatial adapter remains trainable."""
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def permanently_frozen_parameters(self) -> Iterable[nn.Parameter]:
        """Expose parameters that the Ultralytics trainer must never reactivate."""
        return self.encoder.parameters()

    def train(self, mode: bool = True) -> LightlyDINOv3Backbone:
        """Set adapter mode while keeping the frozen DINOv3 encoder in evaluation mode."""
        super().train(mode)
        self._freeze_encoder()
        return self

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Normalize an Ultralytics image tensor and return P3/P4/P5 features."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"DINOv3 expects BCHW RGB input, but received shape {tuple(x.shape)}.")
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError(
                f"DINOv3 RT-DETRv4 input height and width must be divisible by 32, but received {tuple(x.shape[-2:])}."
            )
        features = self.pyramid((x - self.mean) / self.std)
        expected_shapes = tuple((x.shape[-2] // stride, x.shape[-1] // stride) for stride in (8, 16, 32))
        if len(features) != 3 or any(feature.shape[-2:] != shape for feature, shape in zip(features, expected_shapes)):
            shapes = tuple(tuple(feature.shape) for feature in features)
            raise RuntimeError(f"LightlyTrain DINOv3 returned invalid P3/P4/P5 feature shapes: {shapes}.")
        return features

    def extra_repr(self) -> str:
        """Return the LightlyTrain model and feature-pyramid configuration."""
        return (
            f"model_name={self.model_name!r}, feature_dim={self.feature_dim}, out_channels={self.out_channels[0]}, "
            f"interaction_indexes={self.interaction_indexes}, frozen=True"
        )
