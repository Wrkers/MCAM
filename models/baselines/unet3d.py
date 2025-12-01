import os
import math
import sys
import torch
import torch.nn
from pathlib import Path
import importlib
import importlib.util


# 自动注册本地3D U-Net代码路径（位于 baselines/3DUnetCNN-master）
_BASE_DIR = Path(__file__).resolve().parent
_UNET3D_ROOT = _BASE_DIR / "3DUnetCNN-master"
if _UNET3D_ROOT.exists():
    unet3d_path = str(_UNET3D_ROOT)
    if unet3d_path not in sys.path:
        sys.path.insert(0, unet3d_path)


def _load_unet3d_models():
    """尝试优先导入pip版本，如失败则加载本地源码。"""
    try:
        return importlib.import_module("unet3d.models")
    except ModuleNotFoundError:
        models_init = _UNET3D_ROOT / "unet3d" / "models" / "__init__.py"
        if models_init.exists():
            spec = importlib.util.spec_from_file_location(
                "_unet3d_models_impl", str(models_init)
            )
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)  # type: ignore[arg-type]
            return module
        raise ModuleNotFoundError(
            "未找到'unet3d'模块。请确认models/baselines/3DUnetCNN-master存在，"
            "或手动安装pytorch-3dunet（pip install git+https://github.com/wolny/pytorch-3dunet.git）。"
        )


models = _load_unet3d_models().pytorch


def fetch_model_by_name(model_name, *args, **kwargs):
    try:
        return getattr(models, model_name)(*args, **kwargs)
    except AttributeError:
        raise ValueError("model name {} not supported".format(model_name))


def build_or_load_model(model_name, model_filename, n_gpus=0, strict=False, **kwargs):
    model = fetch_model_by_name(model_name, **kwargs)
    if n_gpus > 1:
        model = model.cuda()
        model = torch.nn.DataParallel(model).cuda()
    elif n_gpus > 0:
        model = model.cuda()
    if model_filename and os.path.exists(model_filename):
        if n_gpus > 0:
            state_dict = torch.load(model_filename)
        else:
            state_dict = torch.load(model_filename, map_location=torch.device('cpu'))
        model = load_state_dict(model, state_dict, n_gpus=n_gpus, strict=strict)
    return model


def load_state_dict(model, state_dict, n_gpus, strict=False):
    try:
        if not strict:
            state_dict = match_state_dict_shapes(model.state_dict(), state_dict)
        model.load_state_dict(state_dict, strict=strict)
    except RuntimeError as error:
        if n_gpus > 1:
            if not strict:
                state_dict = match_state_dict_shapes(model.module.state_dict(), state_dict)
            model.module.load_state_dict(state_dict, strict=strict)
        else:
            raise error
    return model


def match_state_dict_shapes(fixed_state_dict, moving_state_dict):
    for key in fixed_state_dict:
        if key in moving_state_dict and fixed_state_dict[key].size() != moving_state_dict[key].size():
            moving_state_dict[key] = match_tensor_sizes(fixed_state_dict[key], moving_state_dict[key])
    return moving_state_dict


def match_tensor_sizes(fixed_tensor, moving_tensor):
    fixed_tensor_size = fixed_tensor.size()
    moving_tensor_size = moving_tensor.size()
    for dim in range(len(moving_tensor_size)):
        if fixed_tensor_size[dim] > moving_tensor_size[dim]:
            moving_tensor = torch.cat([moving_tensor] *
                                      int(math.ceil(fixed_tensor_size[dim] / moving_tensor_size[dim])),
                                      dim=dim)
        if fixed_tensor_size[dim] != moving_tensor_size[dim]:
            moving_tensor = moving_tensor.narrow(dim=dim, start=0, length=fixed_tensor_size[dim])
    return moving_tensor
