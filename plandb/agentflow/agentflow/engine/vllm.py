# Reference: https://github.com/zou-group/textgrad/blob/main/textgrad/engine/openai.py

try:
    import vllm
except ImportError:
    raise ImportError("If you'd like to use VLLM models, please install the vllm package by running `pip install vllm`.")

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("If you'd like to use VLLM models, please install the openai package by running `pip install openai`.")

import os
import json
import re
import base64
import platformdirs
from typing import Any, List, Union
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from .base import EngineLM, CachedEngine

class ChatVLLM(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="Qwen/Qwen2.5-VL-3B-Instruct",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=False,
        use_cache: bool=True,
        base_url=None,
        api_key=None,
        check_model: bool=True,
        **kwargs):
        """
        :param model_string:
        :param system_prompt:
        :param is_multimodal:
        """

        self.model_string = model_string
        self.use_cache = use_cache
        self.system_prompt = system_prompt
        self.is_multimodal = is_multimodal
        self.temperature = kwargs.get("temperature", 0.7)
        self.frequency_penalty = kwargs.get("frequency_penalty", 1.2)
        self.presence_penalty = kwargs.get("presence_penalty", 0)

        if self.use_cache:
            root = platformdirs.user_cache_dir("agentflow")
            cache_path = os.path.join(root, f"cache_vllm_{self.model_string}.db")
            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)
            super().__init__(cache_path=cache_path)
        
        self.base_url = base_url or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        self.api_key = api_key or os.environ.get("VLLM_API_KEY", "dummy-token")

        try:
            self.client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
            )
        except Exception as e:
            raise ValueError(f"Failed to connect to VLLM server at {self.base_url}. Please ensure the server is running and try again.")

    @retry(wait=wait_random_exponential(min=1, max=3), stop=stop_after_attempt(3))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, **kwargs):
        try:
            if isinstance(content, str):
                return self._generate_text(content, system_prompt=system_prompt, **kwargs)
            
            elif isinstance(content, list):
                if all(isinstance(item, str) for item in content):
                    full_text = "\n".join(content)
                    return self._generate_text(full_text, system_prompt=system_prompt, **kwargs)

                elif any(isinstance(item, bytes) for item in content):
                    if not self.is_multimodal:
                        raise NotImplementedError(
                            f"Multimodal generation is only supported for {self.model_string}. "
                            "Consider using a multimodal model like 'gpt-4o'."
                        )
                    return self._generate_multimodal(content, system_prompt=system_prompt, **kwargs)

                else:
                    raise ValueError("Unsupported content in list: only str or bytes are allowed.")
                
        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e.args}")
            return {
                "error": type(e).__name__,
                "message": str(e),
                "details": getattr(e, 'args', None)
            }
        
    def _structured_request_kwargs(self, response_format) -> dict:
        """Ask vLLM to constrain the reply to a Pydantic schema.

        Uses the standard OpenAI json_schema response_format. vLLM's older
        extra_body guided_json is silently ignored by newer vLLM (e.g. 0.26, the
        version that serves the model), which would return unconstrained prose without an error.
        """
        if response_format is not None and hasattr(response_format, "model_json_schema"):
            name = getattr(response_format, "__name__", None) or type(response_format).__name__
            return {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": response_format.model_json_schema()},
                }
            }
        return {}

    def _schema_cache_suffix(self, response_format) -> str:
        """Put the schema on the cache key so guided and free-form replies are not mixed.

        The same prompt can be sent with no schema or with different models
        (NextStep vs ToolCommand). Without this, a cached prose hit would be
        reused for a JSON call.
        """
        if response_format is None:
            return ""
        name = getattr(response_format, "__name__", None) or type(response_format).__name__
        if hasattr(response_format, "model_json_schema"):
            try:
                schema = json.dumps(response_format.model_json_schema(), sort_keys=True)
                return f"\nresponse_format:{name}:{schema}"
            except Exception:
                return f"\nresponse_format:{name}"
        return f"\nresponse_format:{name}"

    def _strip_code_fences(self, text: str) -> str:
        """Remove optional markdown fences (``` or ```json) so JSON parsing can run."""
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
            stripped = re.sub(r"\s*```$", "", stripped)
        return stripped.strip()

    def _parse_structured_response(self, text: Any, response_format):
        """Turn vLLM's JSON string into a Pydantic object, matching OpenAI's .parse() return.

        On failure, return the raw string so callers can regex-parse it.
        """
        if response_format is None or not isinstance(text, str):
            return text
        if not hasattr(response_format, "model_validate_json"):
            return text
        candidate = self._strip_code_fences(text)
        try:
            return response_format.model_validate_json(candidate)
        except Exception:
            try:
                return response_format.model_validate(json.loads(candidate))
            except Exception:
                return text

    # Hybrid-thinking models (e.g. qwen38-27b) think by default; the hidden reasoning
    # tokens count against max_tokens. Templates without the flag (Qwen2.5) ignore it.
    _EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}

    def _create_chat_completion(self, messages, request_kwargs: dict, structured_kwargs: dict):
        """Call vLLM; if the json_schema response_format is rejected, retry the same request without it."""
        create_kwargs = {
            "model": self.model_string,
            "messages": messages,
            "extra_body": self._EXTRA_BODY,
            **request_kwargs,
            **structured_kwargs,
        }
        try:
            return self.client.chat.completions.create(**create_kwargs)
        except Exception as e:
            if structured_kwargs:
                print(f"vLLM response_format rejected ({e}); retrying without structured output.")
                fallback_kwargs = {
                    "model": self.model_string,
                    "messages": messages,
                    "extra_body": self._EXTRA_BODY,
                    **request_kwargs,
                }
                return self.client.chat.completions.create(**fallback_kwargs)
            raise

    def _sampling_kwargs(self, top_p, temperature=None, **kwargs) -> dict:
        """Use constructor sampling settings unless a call overrides them.

        top_p is the exception: it comes from the generate methods' default (0.99)
        or the call, never the constructor.
        Structured replies use the same penalties as free-form ones.
        """
        if temperature is None:
            temperature = kwargs.get("temperature", self.temperature)
        frequency_penalty = kwargs.get("frequency_penalty", self.frequency_penalty)
        presence_penalty = kwargs.get("presence_penalty", self.presence_penalty)
        return {
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "temperature": temperature,
            "top_p": top_p,
        }

    def _generate_text(
        self, prompt, system_prompt=None, max_tokens=2048, top_p=0.99, response_format=None, **kwargs
    ):
        """Generate text, optionally constrained by response_format.

        Cache stores raw strings (not Pydantic objects). Cache hits are still
        parsed so structured callers get a model, not leftover text.
        """
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        if self.use_cache:
            cache_key = sys_prompt_arg + prompt + self._schema_cache_suffix(response_format)
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return self._parse_structured_response(cache_or_none, response_format)

        messages = [
            {"role": "system", "content": sys_prompt_arg},
            {"role": "user", "content": prompt},
        ]
        request_kwargs = {
            "stop": None,
            "max_tokens": max_tokens,
            **self._sampling_kwargs(top_p=top_p, **kwargs),
        }
        response = self._create_chat_completion(
            messages, request_kwargs, self._structured_request_kwargs(response_format)
        )
        text = response.choices[0].message.content

        if self.use_cache:
            self._save_cache(cache_key, text)  # raw text only; parse on read
        return self._parse_structured_response(text, response_format)

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)

    def _format_content(self, content: List[Union[str, bytes]]) -> List[dict]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                base64_image = base64.b64encode(item).decode('utf-8')
                formatted_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                })
            elif isinstance(item, str):
                formatted_content.append({
                    "type": "text",
                    "text": item
                })
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_multimodal(
        self, content: List[Union[str, bytes]], system_prompt=None, temperature=None, max_tokens=2048, top_p=0.99, response_format=None, **kwargs
    ):
        """Same structured-output path as _generate_text, for image+text prompts."""
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        formatted_content = self._format_content(content)

        if self.use_cache:
            cache_key = sys_prompt_arg + json.dumps(formatted_content) + self._schema_cache_suffix(response_format)
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return self._parse_structured_response(cache_or_none, response_format)

        messages = [
            {"role": "system", "content": sys_prompt_arg},
            {"role": "user", "content": formatted_content},
        ]
        request_kwargs = {
            "max_tokens": max_tokens,
            **self._sampling_kwargs(
                temperature=temperature, top_p=top_p, **kwargs
            ),
        }
        response = self._create_chat_completion(
            messages, request_kwargs, self._structured_request_kwargs(response_format)
        )
        response_text = response.choices[0].message.content

        if self.use_cache:
            self._save_cache(cache_key, response_text)  # raw text only; parse on read
        return self._parse_structured_response(response_text, response_format)
