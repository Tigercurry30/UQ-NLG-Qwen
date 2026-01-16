from ._load_model import _load_pretrained_model, _load_pretrained_tokenizer

def openai_query(*args, **kwargs):
    from .openai_models import openai_query as _openai_query
    return _openai_query(*args, **kwargs)

def load_model_and_tokenizer(model_name='qwen3-8b-8bit', device='cuda:0', **kwargs):
    # OpenAI 模型：原逻辑保持
    if model_name in {'gpt-3.5-turbo'}:
        return None, None

    # ✅ 新增：本地 Qwen3 8-bit（返回标准 (model, tokenizer)）
    if model_name in {'qwen3-8b-8bit'}:
        import os
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        model_dir = os.environ.get("QWEN3_DIR", "/data/gjm/models/Qwen3-8B")

        # 8-bit 量化配置
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=bnb_cfg,
            device_map=device,              # 例如 "cuda:0" / "cuda:1"
            trust_remote_code=True,
            local_files_only=True,
            **kwargs
        )
        model.eval()
        return model, tokenizer

    # OPT 系列：原逻辑保持
    if model_name in {"opt-2.7b", "opt-1.3b", "opt-6.7b", 'opt-13b'}:
        return load_model_and_tokenizer(f"facebook/{model_name}", device, **kwargs)
    if model_name.startswith('facebook/opt-'):
        return _load_pretrained_model(model_name, device, **kwargs), _load_pretrained_tokenizer(model_name)

    # 其他 HF 模型：原逻辑保持
    return _load_pretrained_model(model_name, device, **kwargs), _load_pretrained_tokenizer(model_name)


def load_tokenizer(model_name='qwen3-8b-8bit', use_fast=False):
    # OpenAI：原逻辑保持
    if model_name in {'gpt-3.5-turbo'}:
        return None

    # ✅ 新增：本地 Qwen3 8-bit 的 tokenizer
    if model_name in {'qwen3-8b-8bit'}:
        import os
        from transformers import AutoTokenizer
        model_dir = os.environ.get("QWEN3_DIR", "/data/gjm/models/Qwen3-8B")
        return AutoTokenizer.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
            use_fast=use_fast
        )

    # OPT：原逻辑保持
    if model_name in {"opt-2.7b", "opt-1.3b", "opt-6.7b", 'opt-13b'}:
        return load_tokenizer(f"facebook/{model_name}", use_fast=use_fast)
    if model_name.startswith('facebook/opt-'):
        return _load_pretrained_tokenizer(model_name, use_fast=use_fast)

    return _load_pretrained_tokenizer(model_name, use_fast=use_fast)