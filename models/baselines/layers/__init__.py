"""
RFNet 所需的 layers 模块

优先加载 `RFNet-main/layers.py` 中的官方实现；若不存在，则回退到
本地的精简实现（用于单元测试或裁剪场景）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


_RFNET_LAYER_PATH = Path(__file__).resolve().parent.parent / "RFNet-main" / "layers.py"
_LAYERS_MODULE = None

if _RFNET_LAYER_PATH.exists():
    spec = importlib.util.spec_from_file_location(
        "_rfnet_layers_impl", str(_RFNET_LAYER_PATH)
    )
    _LAYERS_MODULE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_LAYERS_MODULE)  # type: ignore[arg-type]

if _LAYERS_MODULE is not None:
    # 使用RFNet官方实现
    normalization = _LAYERS_MODULE.normalization
    general_conv3d = _LAYERS_MODULE.general_conv3d
    prm_generator = _LAYERS_MODULE.prm_generator
    prm_generator_laststage = _LAYERS_MODULE.prm_generator_laststage
    region_aware_modal_fusion = _LAYERS_MODULE.region_aware_modal_fusion
else:
    # 回退到简化实现，确保在缺少完整源码时仍可运行
    from .normalization import normalization
    from .conv_layers import general_conv3d
    from .prm_generator import prm_generator, prm_generator_laststage
    from .region_aware_modal_fusion import region_aware_modal_fusion

__all__ = [
    "general_conv3d",
    "normalization",
    "prm_generator",
    "prm_generator_laststage",
    "region_aware_modal_fusion",
]

