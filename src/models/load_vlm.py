"""加载 Qwen2.5-VL（可选 4bit 量化 / LoRA 适配器），训练与推理共用。"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

# 4bit 量化时保持视觉塔与投影层为浮点：
#   - 视觉特征更准；
#   - PEFT modules_to_save=["merger"] 要求权重是浮点，否则会报
#     "only Tensors of floating point dtype can require gradients"。
# 同时列出 visual 与 merger：部分 transformers/bnb 版本对嵌套模块的 skip 匹配不完整。
VISION_MODULES = ["visual", "merger"]

DEFAULT_MIN_PIXELS = 256 * 28 * 28
DEFAULT_MAX_PIXELS = 768 * 28 * 28  # 约 600K 像素；显存紧张可调小


def native_bf16() -> bool:
    """显卡是否原生支持 bf16（算力>=8.0，如 A100/3090/4090）。T4/V100 只能软件模拟，不算。"""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def auto_dtype_name() -> str:
    import torch

    if not torch.cuda.is_available():
        return "float32"
    return "bfloat16" if native_bf16() else "float16"


def dtype_kwarg(dtype) -> Dict[str, Any]:
    """transformers>=4.56 将 torch_dtype 改名为 dtype。"""
    import transformers
    from packaging.version import Version

    key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    return {key: dtype}


def get_model_class():
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    except ImportError as exc:
        raise ImportError(
            "需要 transformers>=4.49 才支持 Qwen2.5-VL，请执行: pip install -U transformers"
        ) from exc
    return ModelCls


def build_bnb_config(compute_dtype):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        llm_int8_skip_modules=VISION_MODULES + ["lm_head"],
    )


def load_processor(
    model_name_or_path: str,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name_or_path)
    # 兼容 4.x（min_pixels/max_pixels 属性）与 5.x（size 字典）
    ip = processor.image_processor
    ip.size = {"shortest_edge": int(min_pixels), "longest_edge": int(max_pixels)}
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = int(min_pixels)
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = int(max_pixels)
    return processor


def adapter_saves_merger(lora_path: Optional[str]) -> bool:
    """适配器是否用 modules_to_save 保存了投影层（这类权重必须在非 4bit 基座上加载）。"""
    if not lora_path:
        return False
    from pathlib import Path
    import json

    cfg = Path(lora_path) / "adapter_config.json"
    if not cfg.exists():
        return False
    data = json.loads(cfg.read_text(encoding="utf-8"))
    saved = data.get("modules_to_save") or []
    return any(str(x).endswith("merger") or str(x) == "merger" for x in saved)


def load_qwen_vl_model(
    model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    *,
    load_4bit: bool = True,
    device_map: str = "auto",
    lora_path: Optional[str] = None,
    torch_dtype: str = "auto",
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[Any, Any]:
    """返回 (model, processor)，已 eval()。"""
    import torch

    if torch_dtype == "auto":
        torch_dtype = auto_dtype_name()
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(torch_dtype, torch.bfloat16)

    # 投影层消融的适配器在 fp16 下保存；挂到 4bit 基座会找 absmax 等量化键而失败
    if load_4bit and adapter_saves_merger(lora_path):
        print("[load] adapter 含 merger，自动禁用 4bit 以匹配训练时的权重格式")
        load_4bit = False

    processor = load_processor(model_name_or_path, min_pixels, max_pixels)

    kwargs: Dict[str, Any] = {"device_map": device_map, **dtype_kwarg(dtype)}
    if load_4bit:
        kwargs["quantization_config"] = build_bnb_config(dtype)

    model = get_model_class().from_pretrained(model_name_or_path, **kwargs)

    if lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_path))

    model.eval()
    return model, processor
