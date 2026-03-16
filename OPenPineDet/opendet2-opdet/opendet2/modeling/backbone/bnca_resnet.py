import torch
import torch.nn.functional as F

from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone import FPN
from detectron2.modeling.backbone.build import BACKBONE_REGISTRY
from detectron2.modeling.backbone.fpn import LastLevelMaxPool, LastLevelP6P7
from detectron2.modeling.backbone.resnet import (
    BasicStem,
    BottleneckBlock,
    DeformBottleneckBlock,
    ResNet,
)

from .eca import ECALayer


class ECABottleneckBlock(BottleneckBlock):
    """ResNet bottleneck block enhanced with ECA attention."""

    def __init__(
        self,
        *args,
        eca_adaptive_k=True,
        eca_k_size=3,
        eca_gamma=2.0,
        eca_b=1.0,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.eca = ECALayer(
            self.out_channels,
            adaptive_k=eca_adaptive_k,
            k_size=eca_k_size,
            gamma=eca_gamma,
            b=eca_b,
        )

    def forward(self, x: torch.Tensor):
        out = self.conv1(x)
        out = F.relu_(out)
        out = self.conv2(out)
        out = F.relu_(out)
        out = self.conv3(out)
        out = self.eca(out)
        shortcut = self.shortcut(x) if self.shortcut is not None else x
        out = out + shortcut
        out = F.relu_(out)
        return out


def _build_bnca_bottom_up(cfg, input_shape):
    norm = cfg.MODEL.RESNETS.NORM
    stem = BasicStem(
        in_channels=input_shape.channels,
        out_channels=cfg.MODEL.RESNETS.STEM_OUT_CHANNELS,
        norm=norm,
    )

    freeze_at = cfg.MODEL.BACKBONE.FREEZE_AT
    out_features = cfg.MODEL.RESNETS.OUT_FEATURES
    depth = cfg.MODEL.RESNETS.DEPTH
    num_groups = cfg.MODEL.RESNETS.NUM_GROUPS
    width_per_group = cfg.MODEL.RESNETS.WIDTH_PER_GROUP
    bottleneck_channels = num_groups * width_per_group
    in_channels = cfg.MODEL.RESNETS.STEM_OUT_CHANNELS
    out_channels = cfg.MODEL.RESNETS.RES2_OUT_CHANNELS
    stride_in_1x1 = cfg.MODEL.RESNETS.STRIDE_IN_1X1
    res5_dilation = cfg.MODEL.RESNETS.RES5_DILATION
    deform_on_per_stage = cfg.MODEL.RESNETS.DEFORM_ON_PER_STAGE
    deform_modulated = cfg.MODEL.RESNETS.DEFORM_MODULATED
    deform_num_groups = cfg.MODEL.RESNETS.DEFORM_NUM_GROUPS

    assert res5_dilation in {1, 2}, "res5_dilation cannot be {}.".format(res5_dilation)
    num_blocks_per_stage = {
        18: [2, 2, 2, 2],
        34: [3, 4, 6, 3],
        50: [3, 4, 6, 3],
        101: [3, 4, 23, 3],
        152: [3, 8, 36, 3],
    }[depth]

    stages = []
    for idx, stage_idx in enumerate(range(2, 6)):
        dilation = res5_dilation if stage_idx == 5 else 1
        first_stride = 1 if idx == 0 or (stage_idx == 5 and dilation == 2) else 2
        stage_kargs = {
            "num_blocks": num_blocks_per_stage[idx],
            "stride_per_block": [first_stride] + [1] * (num_blocks_per_stage[idx] - 1),
            "in_channels": in_channels,
            "out_channels": out_channels,
            "norm": norm,
        }
        if depth >= 50:
            stage_kargs["bottleneck_channels"] = bottleneck_channels
            stage_kargs["stride_in_1x1"] = stride_in_1x1
            stage_kargs["dilation"] = dilation
            stage_kargs["num_groups"] = num_groups

        if depth < 50:
            raise ValueError("BNCA backbone is designed for ResNet-50/101/152 style bottlenecks.")
        elif deform_on_per_stage[idx]:
            stage_kargs["deform_modulated"] = deform_modulated
            stage_kargs["deform_num_groups"] = deform_num_groups
            block_class = DeformBottleneckBlock
        else:
            block_class = ECABottleneckBlock if cfg.BNCA.ENABLED else BottleneckBlock
            stage_kargs["eca_adaptive_k"] = cfg.BNCA.ADAPTIVE_KERNEL
            stage_kargs["eca_k_size"] = cfg.BNCA.K_SIZE
            stage_kargs["eca_gamma"] = cfg.BNCA.GAMMA
            stage_kargs["eca_b"] = cfg.BNCA.B

        if block_class is DeformBottleneckBlock:
            stage_kargs.pop("eca_adaptive_k", None)
            stage_kargs.pop("eca_k_size", None)
            stage_kargs.pop("eca_gamma", None)
            stage_kargs.pop("eca_b", None)

        blocks = ResNet.make_stage(block_class=block_class, **stage_kargs)
        in_channels = out_channels
        out_channels *= 2
        bottleneck_channels *= 2
        stages.append(blocks)

    return ResNet(stem, stages, out_features=out_features, freeze_at=freeze_at)


@BACKBONE_REGISTRY.register()
def build_bnca_resnet_fpn_backbone(cfg, input_shape: ShapeSpec):
    bottom_up = _build_bnca_bottom_up(cfg, input_shape)
    in_features = cfg.MODEL.FPN.IN_FEATURES
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    top_levels = getattr(cfg.MODEL.FPN, "TOP_LEVELS", 1)

    if top_levels == 2:
        top_block = LastLevelP6P7(out_channels, out_channels)
    else:
        top_block = LastLevelMaxPool()

    return FPN(
        bottom_up=bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        norm=cfg.MODEL.FPN.NORM,
        top_block=top_block,
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
