from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

@dataclass
class Qwen3HF8bit:
    model_dir: str
    device: str = "cuda:0"
    max_new_tokens: int = 128

    def __post_init__(self):
        bnb = BitsAndBytesConfig(load_in_8bit=True)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            trust_remote_code=True,
            local_files_only=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            quantization_config=bnb,
            device_map=self.device,   # 固定到一张卡，避免 auto 乱分配
            trust_remote_code=True,
            local_files_only=True,
        )
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompts: List[str], do_sample: bool = True, temperature: float = 0.7, top_p: float = 0.9,
                 max_new_tokens: Optional[int] = None) -> List[str]:
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        outs = []
        for p in prompts:
            inputs = self.tokenizer(p, return_tensors="pt").to(self.device)
            gen = self.model.generate(
                **inputs,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            outs.append(self.tokenizer.decode(gen[0], skip_special_tokens=True))
        return outs