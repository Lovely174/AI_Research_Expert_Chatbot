import json
import requests
import threading
from typing import Dict, Any, Optional
import torch
from config import OLLAMA_API_URL, OLLAMA_MODEL, HF_FALLBACK_MODEL, USE_HF_FALLBACK

class LLMEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(LLMEngine, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
            
        self.ollama_url = OLLAMA_API_URL
        self.ollama_model = OLLAMA_MODEL
        self.hf_model_name = HF_FALLBACK_MODEL
        self.use_hf = USE_HF_FALLBACK
        
        # Lazy loading holders for Hugging Face pipeline
        self.hf_pipeline = None
        self.tokenizer = None
        
        # Track current mode in use
        self.active_mode = "Ollama"  # Default
        self._initialized = True

    def _query_ollama(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.7) -> str:
        """
        Sends request to local Ollama API.
        """
        headers = {"Content-Type": "application/json"}
        
        # Combine system prompt if provided
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System: {system_prompt}\n\nUser: {prompt}\n\nAssistant:"
            
        data = {
            "model": self.ollama_model,
            "prompt": full_prompt,
            "options": {
                "temperature": temperature,
            },
            "stream": False
        }
        
        response = requests.post(self.ollama_url, headers=headers, json=data, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "").strip()
        else:
            raise RuntimeError(f"Ollama returned status code {response.status_code}: {response.text}")

    def _init_hf_pipeline(self):
        """
        Lazy loader for HuggingFace Transformers pipeline.
        """
        if self.hf_pipeline is not None:
            return

        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        
        print(f"Loading local HuggingFace fallback model: {self.hf_model_name}...")
        
        # Determine device
        device = 0 if torch.cuda.is_available() else -1
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.hf_model_name,
            torch_dtype=torch_dtype,
            device_map="auto" if device == 0 else None
        )
        
        self.hf_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        print("HuggingFace model loaded successfully.")

    def _query_hf_fallback(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.7) -> str:
        """
        Uses local HuggingFace transformers pipeline if Ollama is not accessible.
        """
        if not self.use_hf:
            raise RuntimeError("HuggingFace fallback is disabled by configuration.")
            
        self._init_hf_pipeline()
        
        # Format for Chat Models (Qwen / TinyLlama format)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Format text using the tokenizer's chat template
        formatted_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        outputs = self.hf_pipeline(formatted_prompt)
        generated_text = outputs[0]["generated_text"]
        
        # Extract only the newly generated response
        if formatted_prompt in generated_text:
            response = generated_text.replace(formatted_prompt, "").strip()
        else:
            response = generated_text
            
        return response

    def generate(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.7) -> str:
        """
        Generates text using the available LLM (Ollama or Hugging Face fallback).
        Automatically falls back if primary method fails.
        """
        # 1. Try Ollama
        try:
            res = self._query_ollama(prompt, system_prompt, temperature)
            self.active_mode = f"Ollama ({self.ollama_model})"
            return res
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, Exception) as e:
            print(f"Ollama connection failed ({e}). Attempting Hugging Face offline fallback...")
            
        # 2. Try Hugging Face Offline Pipeline
        try:
            res = self._query_hf_fallback(prompt, system_prompt, temperature)
            self.active_mode = f"Hugging Face ({self.hf_model_name})"
            return res
        except Exception as e:
            print(f"Hugging Face fallback failed: {e}")
            self.active_mode = "None (Demo Mode)"
            
        # 3. Last resort: Informative Mock response for offline demo without installations
        return self._generate_mock_demo_response(prompt)

    def _generate_mock_demo_response(self, prompt: str) -> str:
        """
        Generates structured responses for demo purposes when both Ollama and local HuggingFace fail.
        Provides realistic RAG answers based on search context.
        """
        p_lower = prompt.lower()
        
        response_template = (
            "⚠️ **System Mode: Offline Demo Mode**\n"
            "*Both Ollama and local HuggingFace pipelines were not detected. Running on static rule engine.*\n\n"
        )
        
        # Match common prompt actions
        if "summar" in p_lower:
            return response_template + (
                "### Research Paper Summary (Demo)\n\n"
                "**Abstract/Title Summary:**\n"
                "The selected paper introduces a novel paradigm in deep learning, demonstrating that self-attention mechanisms "
                "or structural adaptations can achieve state-of-the-art results across standard datasets.\n\n"
                "**Key Contributions:**\n"
                "- Proposes an alternative to recurrence and convolution, reducing compute budget.\n"
                "- Exhibits linear or optimized computational complexity, allowing scaling to longer sequence contexts.\n"
                "- Achieves significant BLEU/ImageNet accuracy gains over previous models."
            )
        elif "explain" in p_lower:
            return response_template + (
                "### Concept Explanation (Demo)\n\n"
                "**Core Concept:**\n"
                "The concept involves mapping high-dimensional input features through multiple stacked layers of representations, "
                "typically using query, key, and value vectors to compute attention weights. Mathematically, it is defined as:\n\n"
                "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$\n\n"
                "This allows the model to dynamically focus on relevant parts of the input sequence regardless of their absolute distance."
            )
        else:
            return response_template + (
                "Here is an automated response to your query:\n\n"
                f"You asked: *\"{prompt[:60]}...\"*\n\n"
                "To get full conversational AI capabilities, please start a local Ollama server by running:\n"
                "1. `ollama run llama3` (or any preferred local model like `mistral`)\n"
                "2. Keep the server running in the background while interacting with this app."
            )
