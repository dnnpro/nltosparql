"""OpenAI LLM implementation."""

import json
from typing import Any, Dict, List, Optional, Union
from openai import AsyncOpenAI

from .base import BaseLLM, LLMMessage, LLMResponse, FunctionCall


class OpenAIClient(BaseLLM):
    """OpenAI LLM client implementation."""
    
    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, temperature, max_tokens)
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        # Provider-specific request fields, e.g. {"reasoning": {"enabled": False}}.
        self.extra_body = dict(extra_body or {})
    
    async def generate(
        self,
        messages: List[LLMMessage],
        functions: Optional[List[Dict]] = None,
        function_call: Optional[Union[str, Dict]] = None,
    ) -> LLMResponse:
        """
        Generate a response from OpenAI LLM.
        
        Args:
            messages: List of messages in the conversation
            functions: List of available functions for function calling
            function_call: Configuration for function calling
            
        Returns:
            LLMResponse object containing the response
        """
        # Check if we should use tools instead of functions (for OpenRouter)
        # OpenRouter requires tools instead of functions
        if functions and self._should_use_tools():
            # Convert functions to tools format
            tools = []
            for func in functions:
                tool = {
                    "type": "function",
                    "function": {
                        "name": func.get("name", ""),
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {})
                    }
                }
                tools.append(tool)
            
            # Convert function_call to tool_choice
            tool_choice = None
            if function_call:
                if isinstance(function_call, str):
                    tool_choice = function_call
                elif isinstance(function_call, dict):
                    tool_choice = function_call
            
            # Use the tools API
            return await self.generate_with_tools(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice
            )
        
        # Otherwise use the old functions API
        # Convert messages to OpenAI format
        openai_messages = []
        for msg in messages:
            message_dict: Dict[str, Any] = {"role": msg.role}
            if msg.content:
                message_dict["content"] = msg.content
            if msg.name:
                message_dict["name"] = msg.name
            if msg.function_call:
                message_dict["function_call"] = {
                    "name": msg.function_call.name,
                    "arguments": json.dumps(msg.function_call.arguments),
                }
            openai_messages.append(message_dict)
        
        # Prepare request parameters
        params = {
            "model": self.model,
            "messages": openai_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        if functions:
            params["functions"] = functions
        if function_call:
            params["function_call"] = function_call
        
        # Make the API call
        response = await self.client.chat.completions.create(**params)
        
        # Extract response content and function calls
        choice = response.choices[0]
        message = choice.message
        
        function_calls = []
        if message.function_call:
            try:
                arguments = json.loads(message.function_call.arguments)
            except json.JSONDecodeError:
                arguments = {}
            
            function_calls.append(
                FunctionCall(
                    name=message.function_call.name,
                    arguments=arguments,
                )
            )
        
        return LLMResponse(
            content=message.content,
            function_calls=function_calls,
            finish_reason=choice.finish_reason or "stop",
        )
    
    def _should_use_tools(self) -> bool:
        """
        Check if we should use tools API instead of functions API.
        
        Returns:
            True if we should use tools API (for OpenRouter)
        """
        # Check if base_url contains openrouter.ai
        if hasattr(self.client, 'base_url') and self.client.base_url:
            return 'openrouter.ai' in str(self.client.base_url)
        
        # Check if model name suggests OpenRouter
        openrouter_models = ['deepseek/deepseek', 'openrouter/', 'anthropic/', 'google/']
        for model_prefix in openrouter_models:
            if model_prefix in self.model:
                return True
        
        return False
    
    async def generate_with_tools(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
    ) -> LLMResponse:
        """
        Generate a response with tool calls (OpenAI-style).

        Assistant messages carry their `tool_calls` (with the ids the model gave them) and
        tool results answer them by `tool_call_id`, as the API requires.
        """
        params: Dict[str, Any] = {
            "model": self.model,
            "messages": [self._to_openai(msg) for msg in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            params["tools"] = tools
        if tool_choice:
            params["tool_choice"] = tool_choice
        extra = dict(self.extra_body)
        if self._is_openrouter():
            # Ask OpenRouter to report the cost of each call in `usage`.
            extra.setdefault("usage", {"include": True})
        if extra:
            params["extra_body"] = extra

        response = await self.client.chat.completions.create(**params)
        choice = response.choices[0]
        message = choice.message

        function_calls = []
        for tool_call in message.tool_calls or []:
            if tool_call.type != "function":
                continue
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            function_calls.append(
                FunctionCall(
                    name=tool_call.function.name,
                    arguments=arguments,
                    tool_call_id=tool_call.id,
                )
            )

        return LLMResponse(
            content=message.content,
            function_calls=function_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=self._usage(response),
        )

    def _is_openrouter(self) -> bool:
        return "openrouter.ai" in str(getattr(self.client, "base_url", "") or "")

    @staticmethod
    def _usage(response: Any) -> Dict[str, Any]:
        usage = getattr(response, "usage", None)
        if usage is None:
            return {}
        data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        out = {
            "prompt_tokens": data.get("prompt_tokens") or 0,
            "completion_tokens": data.get("completion_tokens") or 0,
        }
        if data.get("cost") is not None:
            out["cost"] = data["cost"]
        return out

    @staticmethod
    def _to_openai(msg: LLMMessage) -> Dict[str, Any]:
        """One message in the chat-completions format."""
        if msg.role in ("tool", "function"):
            return {
                "role": "tool",
                "tool_call_id": msg.tool_call_id or msg.name or "call_0",
                "content": msg.content or "",
            }
        out: Dict[str, Any] = {"role": msg.role, "content": msg.content or ""}
        calls = list(msg.tool_calls) or ([msg.function_call] if msg.function_call else [])
        if calls:
            out["tool_calls"] = [
                {
                    "id": call.tool_call_id or f"call_{i}",
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for i, call in enumerate(calls)
            ]
        return out
