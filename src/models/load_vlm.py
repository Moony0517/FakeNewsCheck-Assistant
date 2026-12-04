"""加载 Qwen2.5-VL（可选 QLoRA / LoRA 适配器）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def load_qwen_vl_model(
    model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    *,
    load_4bit: bool = True,
    device_map: str = "auto",
    lora_path: Optional[str] = None,
    torch_dtype: str = "bfloat16",
) -> Tuple[Any, Any]:
    """
    返回 (model, processor)。

    依赖：transformers>=4.45, peft, bitsandbytes(可选 4bit), qwen-vl-utils(可选)
    """
    import torch
    from transformers import AutoProcessor

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(torch_dtype, torch.bfloat16)

    processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": device_map,
    }

    if load_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        model_kwargs["torch_dtype"] = dtype

    # Qwen2.5-VL 在新版 transformers 中对应 AutoModelForVision2Seq / 专用类
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
    except ImportError:
        from transformers import AutoModelForVision2Seq as ModelCls

    model = ModelCls.from_pretrained(model_name_or_path, **model_kwargs)

    if lora_path:
        from peft import PeftModel

        lora_path = str(Path(lora_path))
        model = PeftModel.from_pretrained(model, lora_path)

    model.eval()
    return model, processor
