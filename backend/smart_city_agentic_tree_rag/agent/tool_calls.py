"""Model tool calls for query tree execution."""
import json
import os
import re

from langchain_core.messages import HumanMessage, ToolMessage

from ..llm_mode import invoke_llm
from ..token_budget import count_payload_tokens, prefix_by_tokens


def _function(name, description, properties):
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False},
    }}


class InvalidToolCall(ValueError):
    """The provider response did not match an offered tool schema."""


def _request(llm, messages, tools, *, optional=False):
    descriptions = {item["function"]["name"]: item["function"]["parameters"] for item in tools}
    choice = ({"type": "function", "function": {"name": next(iter(descriptions))}}
              if len(tools) == 1 else "required")
    if optional:
        choice = "auto"
    reason = ""
    for _ in range(2):
        reply = invoke_llm(llm, messages, tools=tools, tool_choice=choice, max_tokens=1024)
        calls = getattr(reply, "tool_calls", []) or []
        invalid = getattr(reply, "invalid_tool_calls", []) or []
        if optional and not calls and not invalid:
            return reply, None
        reason = "Expected exactly one tool call."
        if invalid:
            reason = "Tool arguments could not be parsed as JSON."
        elif len(calls) == 1:
            call = calls[0]
            schema = descriptions.get(call.get("name"))
            args = call.get("args")
            if not call.get("id"):
                reason = "Tool call ID is missing."
            elif not schema:
                reason = "Tool name is not registered for this step."
            elif not isinstance(args, dict) or set(args) != set(schema["required"]):
                reason = "Expected exactly these argument fields: " + ", ".join(schema["required"])
            else:
                bad = [key for key, spec in schema["properties"].items()
                       if type(args[key]) not in {"string": (str,), "integer": (int,), "number": (int, float)}[spec["type"]]
                       or ("enum" in spec and args[key] not in spec["enum"])]
                if not bad:
                    return reply, call
                reason = "Invalid argument type or value for: " + ", ".join(bad)
        if len(calls) == 1 and not invalid and calls[0].get("id") and calls[0].get("name") in descriptions:
            messages.extend([reply, ToolMessage(
                content=json.dumps({"error": "invalid_tool_call", "message": reason}),
                tool_call_id=calls[0]["id"],
            )])
        else:
            messages.append(HumanMessage(content=reason + " Use an offered tool with valid arguments."))
    raise InvalidToolCall(reason)


def execute_model_tool(llm, name, tool, kwargs, task, *, memory=None, operation_cache=None, node_id="", retrieval_task=""):
    """Execute a source-bound call and feed bounded evidence back by call ID."""
    execute = _function(name, "Execute the query-tree task on its bound sources.",
                        {"operation": {"type": "string", "enum": ["execute"]}})
    messages = [HumanMessage(content=(
        "Call the available tool to execute this task. Sources and permissions are bound by the server.\n"
        + prefix_by_tokens(task, 2500)
    ))]
    available = [execute]
    secondary_tools = {}
    if name == "table":
        schema = _function(
            "lookup_exact_name", "Read Name, Lat and Long for an exact place name in the bound CSV.",
            {"name": {"type": "string"}},
        )
        secondary_tools["lookup_exact_name"] = (
            schema, lambda name: tool.lookup_exact_name(name, kwargs["pointers"]),
        )
    from ..tools.osm_category_evidence import _local_osm_index_path
    from ..tools.osm_object_attributes import lookup_object_tag, summarize_nearby_amenities

    if name in {"table", "geo"} and _local_osm_index_path():
        schema = _function(
            "lookup_osm_object_tag",
            "Read a tag on OSM objects selected by exact name or typed object ID. "
            "Use for an object's own attributes. Returns counts and source IDs.",
            {"selector": {"type": "string", "enum": ["name", "object_id"]},
             "value": {"type": "string"}, "tag": {"type": "string"}},
        )
        secondary_tools["lookup_osm_object_tag"] = (schema, lookup_object_tag)
        schema = _function(
            "summarize_nearby_osm_amenities",
            "Aggregate OSM amenity objects around coordinates verified by a source. "
            "Specify radius in metres; category is an OSM amenity value or an empty string for all.",
            {"latitude": {"type": "number"}, "longitude": {"type": "number"},
             "radius_m": {"type": "number"}, "category": {"type": "string"}},
        )
        secondary_tools["summarize_nearby_osm_amenities"] = (schema, summarize_nearby_amenities)

    reused_calls = set()

    def run_secondary(call):
        _, handler = secondary_tools[call["name"]]
        try:
            if operation_cache is None:
                return handler(**call["args"])
            from copy import deepcopy

            source_scope = kwargs.get("pointers", []) if call["name"] == "lookup_exact_name" else []
            key = ("structured-data-tool", call["name"], json.dumps(
                {"args": call["args"], "sources": source_scope}, sort_keys=True, default=str,
            ))
            value, reused = operation_cache.compute(
                key, lambda: handler(**call["args"]),
                retain=lambda item: item.get("status") in {"completed", "verified", "no_match"},
            )
            if reused:
                reused_calls.add(call["id"])
            return deepcopy(value)
        except ValueError as exc:
            return {"status": "incomplete", "summary": str(exc), "data": None}

    seen_notes = set()
    evidence_ids = set()
    memory_write = _function(
        "memory_write", "Share a short finding or evidence gap with parallel nodes. "
        "Cite a data tool call from this node. Continue working after writing.",
        {"summary": {"type": "string"}, "evidence_call_id": {"type": "string"}},
    )
    if memory is not None:
        notes = memory.recall(retrieval_task, node_id, seen_notes)
        if notes:
            messages[0] = HumanMessage(content=messages[0].content + "\nShared peer notes "
                                       "(check applicability): " + json.dumps(notes, ensure_ascii=False))

    from ..tools.sql_audit import sql_attempts

    execution_records = []

    def run_executor(call, arguments):
        attempts = []
        record = {"call_id": call["id"], "arguments": call["args"], "sql_attempts": attempts}
        execution_records.append(record)
        token = sql_attempts.set(attempts)
        try:
            response = tool.execute(**arguments)
            if isinstance(response, dict):
                record.update(status=response.get("status"), summary=response.get("summary"),
                              error=response.get("error"))
            return response
        except Exception as exc:
            record.update(status="error", error_type=type(exc).__name__, error=str(exc)[:1200])
            raise
        finally:
            sql_attempts.reset(token)

    available.extend(schema for schema, _ in secondary_tools.values())
    reply, call = _request(llm, messages, available)
    result = run_secondary(call) if call["name"] in secondary_tools else run_executor(call, kwargs)
    if not isinstance(result, dict):
        return result
    if result.get("data") is not None:
        evidence_ids.add(call["id"])
    audit = [{"id": call["id"], "name": call["name"], "arguments": call["args"]}]
    result["model_tool_calls"] = audit
    result["tool_execution_records"] = execution_records
    data = result.get("data")
    evidence = {"status": result.get("status"), "data": data,
                "summary": result.get("summary")}
    budget = 4000
    truncated = count_payload_tokens(evidence) > budget
    collections = {}

    def collect(value, path):
        if isinstance(value, list):
            collections[path] = value
        elif isinstance(value, dict):
            for key, child in value.items():
                escaped = str(key).replace("~", "~0").replace("/", "~1")
                collect(child, f"{path}/{escaped}")

    page_tool = _function("read_result_page", "Read a page from a listed result section.",
                          {"section": {"type": "string"}, "offset": {"type": "integer"}})
    refine = _function(
        "refine_query",
        "Run a revised query on the same sources. Narrow filters, select needed columns, "
        "or aggregate when that answers the original task. Preserve its scope and constraints.",
        {"query": {"type": "string"}},
    )

    complete = _function(
        "complete_task", "Finish the node after checking the evidence. "
        "Report incomplete if the available results cannot establish the answer.",
        {"status": {"type": "string", "enum": ["completed", "incomplete"]},
         "reason": {"type": "string"}},
    )

    def page(section, offset):
        items = collections.get(section)
        if items is None or not 0 <= offset < len(items):
            return {"error": "Invalid section or offset. Use the section list and a valid offset."}
        preview = items[offset:offset + 12]
        while preview and count_payload_tokens(preview) > 2800:
            preview.pop()
        next_offset = offset + max(1, len(preview))
        return {"section": section, "offset": offset, "items": preview,
                "total_items": len(items), "next_offset": next_offset if next_offset < len(items) else None,
                "oversized_item_omitted": not preview, "partial": len(preview) < len(items)}

    def present(current, current_evidence):
        collections.clear()
        if count_payload_tokens(current_evidence) <= budget:
            return current_evidence
        collect(current.get("data"), "/data")
        sections = [{"section": key, "items": len(values)} for key, values in collections.items() if values]
        while sections and count_payload_tokens(sections) > 600:
            sections = sections[:len(sections) // 2]
        output = {"status": current.get("status"), "truncated": True,
                  "summary": prefix_by_tokens(str(current.get("summary", "")), 300),
                  "sections": sections,
                  "notice": "Tool output exceeded its token budget. Use refine_query with tighter "
                            "source filters, fewer columns, or a source-side aggregate if more evidence is needed. "
                            "The full result remains available to downstream nodes without reading pages. "
                            "Omitted data must not be treated as absent from the source."}
        if sections:
            output["preview"] = page(sections[0]["section"], 0)
        return output

    output = present(result, evidence)
    max_steps = max(1, min(64, int(os.getenv("CITY_TOOL_AGENT_MAX_STEPS", "16"))))
    completion = None
    successful_execution = result.get("status") in {"completed", "verified"}
    messages.insert(0, HumanMessage(content=(
        "After each tool result, decide whether this node's evidence requirement is met. "
        "If met, immediately emit the tool call complete_task with arguments "
        '{"status":"completed","reason":"state the verified result and its source"}. '
        "A truncated preview does not mean the underlying query failed or lost rows. "
        "Downstream nodes receive the full result. For a node that only retrieves records for another node, "
        "use the tool status, count and fields to confirm retrieval without reconstructing every row. "
        "If a required fact is still missing, identify that fact and change the actual query: "
        "add a meaningful filter, select the needed fields, or aggregate at the source. "
        "Emit the tool call refine_query with arguments "
        '{"query":"write the revised operation and the concrete condition or aggregation"}, '
        "or use a more specific registered tool. Do not resubmit an equivalent query or merely change "
        "the order or page size unless order or paging is required by the task. "
        "If available tools cannot close the evidence gap, emit complete_task with status incomplete "
        "and explain the gap. Use structured tool calls for all these actions."
        + (" Share reusable findings promptly with memory_write. Peer notes are leads; "
           "verify their source and applicability before relying on them." if memory is not None else "")
    )))
    for _ in range(max_steps):
        if memory is not None:
            output = {**output, "current_tool_call_id": call["id"]}
            notes = memory.recall(retrieval_task, node_id, seen_notes)
            if notes:
                enriched = {**output, "shared_peer_notes": notes}
                if count_payload_tokens(enriched) <= budget:
                    output = enriched
                else:
                    output = {"shared_peer_notes": notes,
                              "notice": "Current result exceeded the combined preview budget.",
                              "tool_result_preview": prefix_by_tokens(
                                  json.dumps(output, ensure_ascii=False, default=str), 2000)}
        if count_payload_tokens(output) > budget:
            output = {"truncated": True, "notice": "This tool response exceeded its token budget."}
        messages.extend([reply, ToolMessage(content=json.dumps(output, ensure_ascii=False, default=str),
                                            tool_call_id=call["id"])])
        while len(messages) > 4 and count_payload_tokens(
            [message.content for message in messages]
        ) > 12000:
            # Drop the oldest complete call/result pair, preserving the task.
            del messages[2:4]
        offered = [refine, complete]
        if memory is not None and evidence_ids:
            offered.append(memory_write)
        offered.extend(schema for schema, _ in secondary_tools.values())
        if collections:
            offered.append(page_tool)
        try:
            reply, call = _request(llm, messages, offered)
        except InvalidToolCall as exc:
            completion = {"status": "incomplete", "reason": str(exc)}
            break
        audit.append({"id": call["id"], "name": call["name"], "arguments": call["args"]})
        if call["name"] == "memory_write":
            summary = call["args"]["summary"].strip()
            evidence_id = call["args"]["evidence_call_id"]
            if not summary or evidence_id not in evidence_ids:
                output = {"error": "Provide a summary and a data tool call ID from this node."}
            else:
                output = {"saved_note": memory.write(node_id, prefix_by_tokens(summary, 160), evidence_id)}
            continue
        if call["name"] == "complete_task":
            if call["args"]["status"] == "completed" and not successful_execution:
                output = {"error": "No successful execution supports completion. Refine or report incomplete."}
                continue
            completion = call["args"]
            break
        if call["name"] == "read_result_page":
            output = {"truncated": True, **page(call["args"]["section"], call["args"]["offset"])}
            continue
        if call["name"] in secondary_tools:
            revised = run_secondary(call)
        else:
            revised_query = call["args"]["query"].strip()
            if not revised_query or count_payload_tokens(revised_query) > 1000:
                output = {"truncated": True, "error": "Provide a revised query of 1–1000 tokens."}
                continue
            revised_kwargs = dict(kwargs)
            original, separator, branch = task.partition("\nBranch task:")
            _, target_separator, target_context = branch.partition("\nTarget:")
            revised_kwargs["query"] = (
                f"{original}\nBranch task: {revised_query}{target_separator}{target_context}"
                if separator else revised_query
            )
            if "operation_query" in revised_kwargs:
                revised_kwargs["operation_query"] = revised_query
            try:
                revised = run_executor(call, revised_kwargs)
            except (InvalidToolCall, ValueError) as exc:
                output = {"error": str(exc)[:1200], "error_type": type(exc).__name__}
                continue
            if not isinstance(revised, dict) or revised.get("error") or revised.get("status") == "error":
                output = {"error": str((revised.get("error") or revised.get("summary") or "Refined query failed.")
                                       if isinstance(revised, dict) else "Invalid tool response")[:1200]}
                continue
        if revised.get("data") is not None:
            evidence_ids.add(call["id"])
        successful_execution |= revised.get("status") in {"completed", "verified"}
        output = present(revised, {key: revised.get(key) for key in ("status", "summary", "data")})
        # Keep complete original evidence and attach the new execution separately.
        result.setdefault("refinement_results", []).append(revised)
        if revised.get("data") is not None:
            if not isinstance(result.get("data"), dict):
                result["data"] = {}
            result["data"] = dict(result["data"])
            result["data"]["refined_results"] = [
                item["data"] for item in result["refinement_results"] if item.get("data") is not None
            ]
    if completion is None:
        completion = {"status": "incomplete", "reason": f"Node used its {max_steps} follow-up calls before completing."}
    reason = prefix_by_tokens(completion["reason"], 300)
    result["model_tool_review_status"] = completion["status"]
    result["model_tool_review_reason"] = reason
    if completion["status"] == "incomplete":
        result["status"] = "incomplete"
        result["evidence_gaps"] = [*(result.get("evidence_gaps") or []), reason]
    for item in audit:
        item["reused_result"] = item["id"] in reused_calls
    result["model_tool_output_truncated"] = truncated
    return result


def invoke_operation(llm, prompt, *, response_format, **options):
    """Request a validated function call for an executable operation."""
    from jsonschema import Draft202012Validator
    from types import SimpleNamespace

    specification = response_format["json_schema"]
    name = specification["name"]
    schema = specification["schema"]
    validator = Draft202012Validator(schema)
    tools = [{"type": "function", "function": {
        "name": name, "description": "Submit the operation to execute on the bound data.",
        "strict": True, "parameters": schema,
    }}]
    model = str(getattr(llm, "model_name", "")).casefold()
    base_url = str(getattr(llm, "openai_api_base", None) or getattr(llm, "base_url", "")).casefold()
    mimo_native_calls = model.startswith("mimo") and "xiaomimimo.com" in base_url
    for attempt in range(2):
        request_options = dict(options)
        if mimo_native_calls:
            # The MiMo Token Plan endpoint accepts tool_choice as a string and
            # can put its explicit <tool_call> envelope in message content when
            # response_format is also requested. The strict function schema
            # remains attached to the tool and is validated below.
            request_options.pop("response_format", None)
            reply = invoke_llm(llm, prompt, tools=tools, tool_choice="auto", **request_options)
        else:
            reply = invoke_llm(llm, prompt, tools=tools,
                               tool_choice={"type": "function", "function": {"name": name}},
                               **request_options)
        calls = getattr(reply, "tool_calls", []) or []
        if mimo_native_calls and not calls:
            content = getattr(reply, "content", "")
            match = re.fullmatch(
                r"\s*<tool_call>\s*<function=([A-Za-z0-9_-]+)>(.*?)</function>\s*</tool_call>\s*",
                content if isinstance(content, str) else "", re.DOTALL,
            )
            if match and match.group(1) == name:
                arguments = {}
                body = match.group(2)
                parameters = list(re.finditer(
                    r"<parameter=([A-Za-z0-9_-]+)>(.*?)</parameter>", body, re.DOTALL,
                ))
                consumed = "".join(item.group(0) for item in parameters)
                if parameters and re.sub(r"\s+", "", body.replace(consumed, "")) == "":
                    for item in parameters:
                        key, raw_value = item.group(1), item.group(2).strip()
                        if key in arguments:
                            arguments = {}
                            break
                        try:
                            arguments[key] = json.loads(raw_value)
                        except json.JSONDecodeError:
                            arguments[key] = raw_value
                    if arguments and validator.is_valid(arguments):
                        return SimpleNamespace(
                            content=json.dumps(arguments, ensure_ascii=False),
                            response_metadata={**(getattr(reply, "response_metadata", {}) or {}),
                                               "tool_call_adapter": "mimo_native_markup"},
                        )
        if len(calls) == 1:
            call = calls[0]
            if call.get("id") and call.get("name") == name and validator.is_valid(call.get("args")):
                return SimpleNamespace(content=json.dumps(call["args"], ensure_ascii=False),
                                       response_metadata=getattr(reply, "response_metadata", {}))
        prompt += f"\nPrevious operation was invalid. Call {name} exactly once with valid parameters."
    raise ValueError(f"Model did not return a valid {name} tool call.")
