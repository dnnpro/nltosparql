"""Ollama LLM implementation for local models."""

import json
from typing import Any, Dict, List, Optional, Union
import ollama

from .base import BaseLLM, LLMMessage, LLMResponse, FunctionCall


class OllamaClient(BaseLLM):
    """Ollama LLM client implementation for local models."""
    
    def __init__(
        self,
        model: str = "llama3.1",
        temperature: float = 0.1,
        max_tokens: int = 2000,
        host: Optional[str] = None,
    ):
        super().__init__(model, temperature, max_tokens)
        self.host = host
        
        # Test connection
        try:
            ollama.Client(host=host).list()
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Ollama: {e}")
    
    async def generate(
        self,
        messages: List[LLMMessage],
        functions: Optional[List[Dict]] = None,
        function_call: Optional[Union[str, Dict]] = None,
    ) -> LLMResponse:
        """
        Generate a response from Ollama LLM with native tool calling support.

        `functions` may be plain function definitions or OpenAI-style tools. Ollama has
        no tool_choice: to force a call, pass only the tools the model may use.
        """
        tools = None
        if functions:
            tools = [
                f if f.get("type") == "function" and "function" in f else {
                    "type": "function",
                    "function": {
                        "name": f.get("name", ""),
                        "description": f.get("description", ""),
                        "parameters": f.get("parameters", {}),
                    },
                }
                for f in functions
            ]

        params: Dict[str, Any] = {
            "model": self.model,
            "messages": [self._to_ollama(msg, messages) for msg in messages],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        if tools:
            params["tools"] = tools

        try:
            response = await ollama.AsyncClient(host=self.host).chat(**params)
        except Exception as e:
            raise ConnectionError(f"Ollama API call failed: {e}")

        function_calls = []
        for i, tool_call in enumerate(getattr(response.message, "tool_calls", None) or []):
            arguments = tool_call.function.arguments
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            function_calls.append(
                FunctionCall(
                    name=tool_call.function.name,
                    arguments=dict(arguments or {}),
                    tool_call_id=f"call_{len(messages)}_{i}",
                )
            )

        return LLMResponse(
            content=response.message.content or "",
            function_calls=function_calls,
            finish_reason="tool_calls" if function_calls else "stop",
            usage={
                "prompt_tokens": getattr(response, "prompt_eval_count", 0) or 0,
                "completion_tokens": getattr(response, "eval_count", 0) or 0,
            },
        )

    @staticmethod
    def _to_ollama(msg: LLMMessage, history: List[LLMMessage]) -> Dict[str, Any]:
        """One message in Ollama's chat format (tool results are matched by tool name)."""
        if msg.role in ("tool", "function"):
            name = msg.name or ""
            for earlier in history:
                for call in earlier.tool_calls:
                    if call.tool_call_id and call.tool_call_id == msg.tool_call_id:
                        name = call.name
            return {"role": "tool", "tool_name": name, "content": msg.content or ""}
        out: Dict[str, Any] = {"role": msg.role, "content": msg.content or ""}
        calls = list(msg.tool_calls) or ([msg.function_call] if msg.function_call else [])
        if calls:
            out["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in calls
            ]
        return out

    async def generate_with_tools(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
    ) -> LLMResponse:
        """
        Generate a response with tool calls.
        
        Args:
            messages: List of messages in the conversation
            tools: List of available tools
            tool_choice: Configuration for tool choice
            
        Returns:
            LLMResponse object containing the response
        """
        # For Ollama, tools are treated the same as functions
        return await self.generate(messages, tools, tool_choice)
