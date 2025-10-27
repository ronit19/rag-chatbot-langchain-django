from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import config
import torch
import logging
from typing import List
from langchain_core.documents import Document
logger = logging.getLogger(__name__)
class LLMService:
    def __init__(self):
        self.device = config.DEVICE
        model_name = config.LLM_MODEL_NAME
        logger.info(f"Loading model {model_name} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.gen_config = GenerationConfig(max_new_tokens=256, temperature=0.2, do_sample=False, top_k=50, top_p=0.95, repetition_penalty=1.1)
    def _build_prompt(self, query: str, docs: List[Document]) -> str:
        context_parts = []
        for d in docs:
            s = d.page_content.strip()
            src = d.metadata.get("source", "unknown")
            context_parts.append(f"Source: {src}\n{s}\n---")
        context_text = "\n".join(context_parts)
        prompt = (f"You are an assistant that answers questions using the provided context from sources. "
                  f"If the answer is not contained in the context, say you don't know and answer with best effort.\n\n"
                  f"Context:\n{context_text}\n\nUser Query: {query}\n\nAnswer:")
        return prompt
    def generate_answer(self, query: str, docs: List[Document]) -> str:
        prompt = self._build_prompt(query, docs)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, **self.gen_config.__dict__)
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        if prompt in text:
            answer = text.split(prompt, 1)[1].strip()
        else:
            answer = text[len(prompt):].strip() if text.startswith(prompt[:50]) else text
        return answer
