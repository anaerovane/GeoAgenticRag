"""
Tool Registry — 开放工具注册表

不建立 DataType→Tool 的固定路由
Registry 只声明当前有哪些能力以及各自 input/output contract
"""
from __future__ import annotations

import logging
from typing import Optional, Any

logger = logging.getLogger(__name__)


class ToolInterface:
    """工具接口"""
    name: str = ""
    description: str = ""
    input_contract: dict = {}
    output_contract: dict = {}

    def execute(self, query: str, target: str, pointers: list[dict]) -> dict:
        raise NotImplementedError


class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self._tools: dict[str, Any] = {}

    def register(self, tool: ToolInterface):
        """注册工具"""
        self._tools[tool.name] = tool
        logger.info(f"Tool registered: {tool.name}")

    def unregister(self, name: str):
        """注销工具"""
        if name in self._tools:
            del self._tools[name]

    def get_tool(self, name: str) -> Optional[Any]:
        """获取工具"""
        return self._tools.get(name)

    def has_tool(self, name: str) -> bool:
        """检查工具是否存在"""
        return name in self._tools

    def list_tools(self) -> list[dict]:
        """列出所有工具"""
        return [
            {
                "name": name,
                "description": tool.description,
                "input_contract": tool.input_contract,
            }
            for name, tool in self._tools.items()
        ]

    def discover(self, query: str, modality: str,
                 retrieved_pointers: list[dict]) -> list[str]:
        """根据当前状态发现可用工具"""
        available = []
        for name, tool in self._tools.items():
            available.append(name)
        return available

