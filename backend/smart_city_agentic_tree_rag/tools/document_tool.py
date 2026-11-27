"""
Document Tool — 文档数据操作

面向 PDF/Word/文本 文档数据
支持全文检索、段落提取、摘要生成等
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from .registry import ToolInterface

from ..llm_mode import invoke_llm

logger = logging.getLogger(__name__)


class DocumentTool(ToolInterface):
    """文档工具"""

    name = "document"
    description = "对 PDF/Word/文本 文档进行内容检索、段落提取、摘要生成"
    input_contract = {
        "query": "str — 查询意图",
        "pointers": "list[dict] — 数据源指针，包含 path、sections、page_range",
    }
    output_contract = {
        "summary": "str — 执行结果摘要",
        "data": "any — 执行结果数据",
        "trace": "list[str] — 执行步骤",
    }

    def __init__(self, llm_client: Optional[Any] = None):
        self.llm = llm_client

    def execute(self, query: str, target: str, pointers: list[dict]) -> dict:
        """执行文档操作"""
        trace = []
        results = []
        if not pointers:
            raise ValueError("DocumentTool received no source pointers.")

        for ptr in pointers:
            file_path = ptr.get("path", "")
            if not file_path or not Path(file_path).exists():
                raise FileNotFoundError(f"Document source is unavailable: {file_path!r}.")
            result = self._process_file(file_path, query, ptr, trace)
            if result is None:
                raise RuntimeError(f"Document processing returned no result for {file_path}.")
            results.append(result)

        if results:
            summary = self._summarize_results(results, query)
        else:
            summary = "未找到匹配文档"

        return {
            "summary": summary,
            "conclusion": summary,
            "data": results,
            "tool_used": "document",
            "trace": trace,
        }

    def _process_file(self, file_path: str, query: str,
                      pointer: dict, trace: list[str]) -> dict:
        """处理单个文件"""
        text = self._extract_text(file_path, trace)
        if not text:
            raise ValueError(f"Configured document parser returned empty text: {file_path}.")

        # 找到与 query 最相关的段落
        relevant_passages = self._find_relevant_passages(text, query, trace)

        # 用 LLM 生成摘要
        llm_summary = None
        if self.llm and relevant_passages:
            llm_summary = self._llm_summarize(relevant_passages, query, trace)

        return {
            "file": file_path,
            "total_text_length": len(text),
            "relevant_passages": relevant_passages,
            "llm_summary": llm_summary,
        }

    def _extract_text(self, file_path: str, trace: list[str]) -> Optional[str]:
        """提取文本"""
        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            return self._extract_pdf(file_path, trace)
        elif ext == ".txt":
            return self._extract_txt(file_path, trace)
        elif ext == ".docx":
            return self._extract_docx(file_path, trace)
        elif ext == ".json":
            import json
            with open(file_path, "r", encoding="utf-8-sig", errors="strict") as f:
                payload = json.load(f)
            text = json.dumps(payload, ensure_ascii=False, indent=2)
            if not text.strip():
                raise ValueError(f"Configured JSON parser extracted no content from {file_path}.")
            trace.append(f"Parsed structured JSON into {len(text)} searchable characters")
            return text
        raise ValueError(f"Unsupported document format: {ext!r}.")

    @staticmethod
    def _extract_pdf(file_path: str, trace: list[str]) -> Optional[str]:
        """提取 PDF 文本"""
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            text = "\n".join(page_text for page in pdf.pages
                              if (page_text := page.extract_text()))
        if not text.strip():
            raise ValueError(f"Configured PDF parser extracted no text from {file_path}.")
        trace.append(f"pdfplumber extracted {len(text)} characters")
        return text.strip()

    @staticmethod
    def _extract_txt(file_path: str, trace: list[str]) -> Optional[str]:
        """提取 TXT 文本"""
        with open(file_path, "r", encoding="utf-8-sig", errors="strict") as f:
            text = f.read()
        trace.append(f"Read {len(text)} text characters")
        return text

    @staticmethod
    def _extract_docx(file_path: str, trace: list[str]) -> Optional[str]:
        """提取 DOCX 文本"""
        import docx
        doc = docx.Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
        trace.append(f"docx extracted {len(text)} characters")
        if not text.strip():
            raise ValueError(f"Configured DOCX parser extracted no text from {file_path}.")
        return text

    @staticmethod
    def _find_relevant_passages(text: str, query: str,
                               trace: list[str],
                               window_size: int = 200) -> list[str]:
        """找到与 query 最相关的段落"""
        # 简单滑动窗口匹配
        query_words = set(query.lower().split())
        if not query_words:
            raise ValueError("DocumentTool could not extract searchable terms from the query.")

        best_passages = []
        best_score = 0

        # 按句子分割
        sentences = text.replace("。", "。\n").replace(".", ".\n").replace("！", "！\n").split("\n")
        sentences = [s.strip() for s in sentences if s.strip()]

        for i, sent in enumerate(sentences):
            sent_lower = sent.lower()
            score = sum(1 for w in query_words if w in sent_lower)
            if score > best_score:
                best_score = score
                # 取上下文窗口
                start = max(0, i - 2)
                end = min(len(sentences), i + 3)
                passage = " ".join(sentences[start:end])
                best_passages.append(passage)

        # 去重并限制数量
        unique = list(dict.fromkeys(best_passages))[:5]
        trace.append(f"找到 {len(unique)} 个相关段落")
        return unique

    def _llm_summarize(self, passages: list[str], query: str,
                       trace: list[str]) -> Optional[str]:
        """LLM 摘要"""
        combined = "\n\n".join(passages[:3])
        prompt = f"""基于以下文档内容回答问题:

问题: {query}

文档内容:
{combined}

请给出简洁的回答，基于文档中的事实。"""

        if self.llm is None:
            raise RuntimeError("Document summarization requires the configured LLM.")
        response = invoke_llm(self.llm, prompt)
        summary = response.content.strip() if hasattr(response, "content") else str(response)
        if not summary:
            raise RuntimeError("Configured LLM returned an empty document summary.")
        trace.append(f"LLM summary: {summary[:100]}...")
        return summary

    @staticmethod
    def _summarize_results(results: list[dict], query: str) -> str:
        """汇总结果"""
        summaries = []
        for r in results:
            llm_sum = r.get("llm_summary", "")
            passages = r.get("relevant_passages", [])
            if llm_sum:
                summaries.append(f"{r['file']}: {llm_sum[:150]}")
            elif passages:
                summaries.append(f"{r['file']}: {passages[0][:150]}")
            else:
                summaries.append(f"{r['file']}: 无相关内容")
        return "; ".join(summaries) if summaries else "执行完成"

