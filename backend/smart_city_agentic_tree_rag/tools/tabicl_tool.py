"""
TabICL Tool — 表格数据机器学习预测

基于 TabICL (Tabular In-Context Learning) 模型
支持分类和回归，零样本预测，不需要训练

用法:
- 分类: "预测幼儿园类型" → TabICLClassifier
- 回归: "预测学费数值" → TabICLRegressor
- 异常检测: "哪些数据异常" → 基于预测概率
"""
from __future__ import annotations

import logging
import re
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .registry import ToolInterface

logger = logging.getLogger(__name__)


class TabICLTool(ToolInterface):
    """TabICL 表格预测工具"""

    name = "tabicl"
    description = "TabICL supervised classification/regression and scenario inference on labeled tabular data"
    input_contract = {
        "query": "str — 查询意图 (预测什么)",
        "pointers": "list[dict] — 数据源指针，包含 path、entities、schema",
        "scenario": "optional dict: target, features, baseline feature row, scenario feature row",
    }
    output_contract = {
        "summary": "str — 预测结果摘要",
        "data": "any — 预测结果数据",
        "trace": "list[str] — 执行步骤",
    }

    def __init__(self, task: str = "auto"):
        """
        Args:
            task: 任务类型 — "classification", "regression", "auto" (自动推断)
        """
        self.task = task
        self._model = None

    def _load_model(self, task: str):
        """延迟加载 TabICL 模型"""
        if self._model is not None:
            return self._model

        try:
            if task == "classification":
                from tabicl import TabICLClassifier
                self._model = TabICLClassifier()
                logger.info(f"TabICL: loaded Classifier (model={type(self._model).__name__})")
            elif task == "regression":
                from tabicl import TabICLRegressor
                self._model = TabICLRegressor()
                logger.info(f"TabICL: loaded Regressor (model={type(self._model).__name__})")
            elif task == "classification":
                from tabicl import TabICLClassifier
                self._model = TabICLClassifier()
                logger.info(f"TabICL: loaded Classifier (model={type(self._model).__name__})")
            else:
                raise ValueError(f"TabICL task must be classification or regression, got {task!r}.")

            if self._model is None:
                raise RuntimeError(f"TabICL model load returned None for task={task}")
        except ImportError:
            logger.error("TabICL not installed. Run: pip install tabicl")
            raise
        except Exception as e:
            logger.error(f"TabICL model load failed: {e}")
            raise
        return self._model

    def execute(self, query: str, target: str, pointers: list[dict],
                scenario: dict | None = None,
                prepared_data: dict | None = None) -> dict:
        """执行表格预测"""
        trace = []
        results = []
        if not pointers and not (isinstance(prepared_data, dict) and prepared_data.get("status") == "prepared"):
            raise ValueError("TabICL received no prepared dataset or source pointers.")
        scenario_forecast = "scenario forecasting" in query.casefold()
        if scenario_forecast and scenario is None:
            raise ValueError("Scenario prediction requires explicit baseline and scenario feature values.")
        if scenario is not None and not isinstance(scenario, dict):
            raise TypeError("Prediction scenario must be a JSON object.")
        if scenario is not None and scenario.get("target"):
            target = str(scenario["target"]).strip()
        if (isinstance(prepared_data, dict)
                and prepared_data.get("status") == "prepared"
                and prepared_data.get("headers") and prepared_data.get("rows")):
            joined_sources = prepared_data.get("source_files", [])
            trace.append(
                f"使用内存对齐数据: {len(prepared_data['rows'])} 行, "
                f"{len(prepared_data['headers'])} 列, {len(joined_sources)} 个来源, "
                f"{len(prepared_data.get('joins', []))} 个已验证关联"
            )
            for relation in prepared_data.get("joins", []):
                trace.append(
                    f"关联 {relation['left_key']} = {relation['right_key']} "
                    f"(覆盖率={relation['lookup_coverage']:.1%})"
                )
            for source in prepared_data.get("unjoined_sources", []):
                trace.append(f"未关联来源 {Path(source['path']).name}: {source['reason']}")
            if prepared_data.get("unjoined_sources"):
                raise RuntimeError(
                    "TabICL preparation could not join every supplied table: "
                    + "; ".join(str(item.get("reason", item.get("path", "unknown")))
                                 for item in prepared_data["unjoined_sources"])
                )
            source_label = ";".join(joined_sources) or "in-memory prediction input"
            try:
                result = self._predict_file(
                    source_label, query, {}, trace, target=target,
                    scenario=scenario,
                    loaded_data={"headers": prepared_data["headers"],
                                 "rows": prepared_data["rows"]},
                )
                if result:
                    results.append(result)
            except Exception as exc:
                logger.exception("TabICL prepared-input prediction failed")
                raise RuntimeError(f"TabICL prediction failed for prepared input: {exc}") from exc
            successful = [item for item in results if item.get("result") is not None]
            status = "completed" if successful else "no_usable_prediction"
            summary = (self._summarize_results(successful, query) if successful else
                       "TabICL could not run: " + str((results[0] if results else {}).get(
                           "reason", "Prepared data did not contain a usable target and feature set.")))
            return {
                "summary": summary, "conclusion": summary, "data": results,
                "tool_used": "tabicl", "status": status, "tool_status": status,
                "evidence_gaps": [] if successful else [summary], "trace": trace,
                "prepared_sources": joined_sources,
                "join_audit": prepared_data.get("joins", []),
                "unjoined_sources": prepared_data.get("unjoined_sources", []),
            }
        if prepared_data is not None:
            raise ValueError(f"TabICL received invalid prepared input: {prepared_data!r}.")
        # A retrieval branch may return several pointers to the same uploaded
        # file. Run the expensive model once per distinct path.
        seen_paths = set()
        seen_content = set()

        for ptr in pointers:
            file_path = ptr.get("path", "")
            if not file_path or not Path(file_path).is_file():
                raise FileNotFoundError(f"TabICL source pointer is unavailable: {file_path!r}.")
            canonical_path = str(Path(file_path).resolve())
            if canonical_path in seen_paths:
                continue
            # Retrieval can return unrelated CSVs alongside the requested
            # table. If an explicit target was named, only inspect files that
            # actually contain that column; do not produce predictions for a
            # different task or dataset.
            explicit_target = self._explicit_target(query, target, [])
            if explicit_target:
                try:
                    import csv
                    with open(file_path, "r", encoding="utf-8-sig", errors="strict", newline="") as f:
                        headers = next(csv.reader(f), [])
                    if explicit_target not in headers:
                        raise KeyError(f"{Path(file_path).name} is missing the requested target column {explicit_target!r}.")
                    digest = hashlib.sha256(Path(file_path).read_bytes()).hexdigest()
                    if digest in seen_content:
                        trace.append(f"跳过重复内容文件 {Path(file_path).name}")
                        continue
                    seen_content.add(digest)
                except Exception as exc:
                    raise RuntimeError(f"Cannot inspect TabICL source {file_path}: {exc}") from exc
            seen_paths.add(canonical_path)

            try:
                result = self._predict_file(
                    file_path, query, ptr, trace, target=target, scenario=scenario
                )
                if result:
                    results.append(result)
            except Exception as e:
                raise RuntimeError(f"TabICL prediction failed for {file_path}: {e}") from e

        successful = [item for item in results if item.get("result") is not None]
        status = "completed" if successful else "no_usable_prediction"
        evidence_gaps = [] if successful else [
            item.get("reason", "No retrieved table had a usable prediction target and feature set.")
            for item in results
        ] or ["No retrieved table had a usable prediction target and feature set."]
        if successful:
            summary = self._summarize_results(successful, query)
        else:
            summary = "TabICL could not run: " + "; ".join(evidence_gaps[:5])

        return {
            "summary": summary,
            "conclusion": summary,
            "data": results,
            "tool_used": "tabicl",
            "status": status,
            "tool_status": status,
            "evidence_gaps": evidence_gaps,
            "trace": trace,
        }

    def _predict_file(self, file_path: str, query: str,
                      pointer: dict, trace: list[str], target: str = "",
                      scenario: dict | None = None,
                      loaded_data: dict | None = None) -> dict | None:
        """对单个 CSV 文件执行预测"""
        import csv

        # 读取 CSV
        rows = []
        headers = []
        if (isinstance(loaded_data, dict) and loaded_data.get("headers")
                and loaded_data.get("rows")):
            headers = list(loaded_data["headers"])
            rows = list(loaded_data["rows"])
        else:
            with open(file_path, "r", encoding="utf-8-sig", errors="strict", newline="") as f:
                reader = csv.DictReader(f, strict=True)
                headers = reader.fieldnames or []
                if len(set(headers)) != len(headers):
                    raise ValueError(f"TabICL CSV has duplicate column headers: {file_path}")
                rows = list(reader)

        if not headers or not rows:
            raise ValueError(f"TabICL source has no header or data rows: {file_path}.")
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"TabICL CSV row field count does not match its header: {file_path}")

        trace.append(f"读取 {file_path}: {len(rows)} 行, {len(headers)} 列")

        # If an explicit target was requested, do not silently train on another
        # column (or fall back to classification) when this file lacks it.
        explicit_target = self._explicit_target(query, target, headers)
        if scenario is not None and not explicit_target:
            raise ValueError("Scenario forecasts require an explicit target column.")
        if explicit_target and explicit_target not in headers:
            raise KeyError(f"TabICL source is missing the requested target column {explicit_target!r}.")

        # Resolve task type from the preserved original request. An explicit
        # numeric target defaults to regression unless classification is asked.
        task = self._infer_task(query, rows, headers)
        if explicit_target and explicit_target in headers:
            query_lower = query.casefold()
            classification_requested = any(
                marker in query_lower
                for marker in ("分类", "classification", "classifier")
            )
            if not classification_requested:
                numeric_count = 0
                for row in rows:
                    value = str(row.get(explicit_target, "")).strip().replace(",", "")
                    if not value:
                        continue
                    try:
                        float(value)
                        numeric_count += 1
                    except ValueError:
                        numeric_count = -1
                        break
                if numeric_count >= 10:
                    task = "regression"
        trace.append(f"推断任务: {task}")

        scenario_feature_data = None
        scenario_feature_columns = None
        if scenario is not None:
            scenario_feature_data = scenario.get("scenario", {})
            if not isinstance(scenario_feature_data, dict):
                raise TypeError("Scenario must contain a 'scenario' feature object.")
            requested = scenario.get("features") or list(scenario_feature_data.keys())
            if not isinstance(requested, list) or not requested:
                raise ValueError("Scenario forecast requires at least one named feature column.")
            scenario_feature_columns = [str(name) for name in requested]
            if len(set(scenario_feature_columns)) != len(scenario_feature_columns):
                raise ValueError("Scenario feature list contains duplicate columns.")
            if explicit_target in scenario_feature_columns:
                raise ValueError("The prediction target cannot also be an input feature.")
            absent = [name for name in scenario_feature_columns if name not in headers]
            if absent:
                raise KeyError(f"Training table is missing scenario feature columns: {absent}.")
            non_numeric = []
            for name in scenario_feature_columns:
                valid_numeric = 0
                has_non_numeric = False
                for row in rows:
                    value = str(row.get(name, "")).strip().replace(",", "")
                    if not value or value.casefold() in {"na", "n/a", "nan", "null", "none", "-"}:
                        continue
                    try:
                        float(value)
                        valid_numeric += 1
                    except ValueError:
                        has_non_numeric = True
                        break
                if has_non_numeric or valid_numeric < 10:
                    non_numeric.append(name)
            if non_numeric:
                raise TypeError(f"TabICL scenario features must be numeric: {non_numeric}.")

        # 准备数据
        X, y, feature_names = self._prepare_data(
            rows, headers, query, task=task, target=explicit_target,
            feature_columns=scenario_feature_columns,
        )
        if X is None or len(X) < 10:
            raise ValueError(f"TabICL needs at least 10 valid rows; received {len(X) if X is not None else 0}.")

        # 加载模型并预测
        model = self._load_model(task)

        try:
            # 如果有标签列, 做 fit + predict (演示预测能力)
            if y is not None and len(set(y)) > 1:
                # 分割: 80% 训练, 20% 预测
                split_idx = int(len(X) * 0.8)
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]

                model.fit(np.array(X_train), np.array(y_train))
                y_pred = model.predict(np.array(X_test))

                # 计算准确率 (分类) 或 MSE (回归)
                if task == "classification":
                    accuracy = float(np.mean(np.array(y_pred) == np.array(y_test)))
                    trace.append(f"分类准确率: {accuracy:.2%} ({len(y_test)} 测试样本)")
                    # 收集预测为类别1的具体实体名
                    school_col = None
                    for h in headers:
                        if h.lower() in ("school_name", "name", "学校名称", "school", "centre_name"):
                            school_col = h
                            break
                    pred_positive = []
                    if school_col:
                        for i, pred in enumerate(y_pred):
                            if int(pred) == 1:
                                row_idx = split_idx + i
                                if row_idx < len(rows):
                                    name = rows[row_idx].get(school_col, f"row_{row_idx}")
                                    pred_positive.append(name)
                    result = {
                        "task": "classification",
                        "accuracy": accuracy,
                        "predictions": y_pred[:20],
                        "true_values": y_test[:20],
                        "num_classes": len(set(y)),
                        "pred_positive_entities": pred_positive[:20],
                        "label_col": label_col if 'label_col' in dir() else None,
                    }
                else:
                    mse = float(np.mean((np.array(y_pred) - np.array(y_test)) ** 2))
                    trace.append(f"回归 MSE: {mse:.4f} ({len(y_test)} 测试样本)")
                    result = {
                        "task": "regression",
                        "mse": mse,
                        "predictions": [float(v) for v in y_pred[:20]],
                        "true_values": [float(v) for v in y_test[:20]],
                        "evaluation_split": "file_order_80_20",
                    }
                if scenario is not None:
                    scenario_features = scenario_feature_data
                    baseline_features = scenario.get("baseline")
                    if not isinstance(scenario_features, dict):
                        raise TypeError("Scenario must contain a 'scenario' feature object.")
                    missing = [name for name in feature_names if name not in scenario_features]
                    extra = [name for name in scenario_features if name not in feature_names]
                    if missing or extra:
                        raise ValueError(f"Scenario feature mismatch; missing={missing}, unknown={extra}.")
                    try:
                        scenario_x = np.asarray([[
                            float(str(scenario_features[name]).replace(",", ""))
                            for name in feature_names
                        ]], dtype=np.float32)
                        if not isinstance(baseline_features, dict):
                            raise TypeError("Scenario prediction requires an explicit baseline feature object.")
                        missing_baseline = [name for name in feature_names if name not in baseline_features]
                        extra_baseline = [name for name in baseline_features if name not in feature_names]
                        if missing_baseline or extra_baseline:
                            raise ValueError(f"Baseline feature mismatch; missing={missing_baseline}, unknown={extra_baseline}.")
                        baseline_x = np.asarray([[
                            float(str(baseline_features[name]).replace(",", ""))
                            for name in feature_names
                        ]], dtype=np.float32)
                        baseline_description = "provided baseline feature row"
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Scenario feature values are invalid: {exc}") from exc
                    model.fit(np.asarray(X), np.asarray(y))
                    scenario_prediction = model.predict(scenario_x)[0]
                    baseline_prediction = model.predict(baseline_x)[0]
                    if task == "regression":
                        result["scenario_prediction"] = float(scenario_prediction)
                        result["baseline_prediction"] = float(baseline_prediction)
                        result["scenario_delta"] = float(scenario_prediction - baseline_prediction)
                    else:
                        result["scenario_prediction"] = str(scenario_prediction)
                        result["baseline_prediction"] = str(baseline_prediction)
                    result["baseline_definition"] = baseline_description
                    result["scenario_features"] = scenario_features
                    trace.append("Scenario inference: refit on all labeled rows, then predict baseline and scenario inputs")
            else:
                raise ValueError("TabICL supervised inference requires the explicitly requested target column.")

            return {
                "file": file_path,
                "rows": len(rows),
                "features": feature_names,
                "result": result,
                "target": explicit_target,
            }

        except Exception as e:
            logger.error(f"TabICL prediction failed: {e}")
            raise RuntimeError(f"TabICL model execution failed for {file_path}: {e}") from e

    def _infer_task(self, query: str, rows: list[dict], headers: list[str]) -> str:
        """推断任务类型"""
        query_lower = query.lower()

        # 回归关键词
        regression_keywords = ["预测", "回归", "数值", "价格", "学费", "金额", "多少",
                               "predict", "regression", "value", "cost", "price"]
        for kw in regression_keywords:
            if kw in query_lower:
                # 检查目标列是否是数值
                return "regression"

        # 默认分类
        return self.task if self.task != "auto" else "classification"

    def _prepare_data(self, rows: list[dict], headers: list[str],
                      query: str, task: str = "classification",
                      target: str = "",
                      feature_columns: list[str] | None = None
                      ) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
        """
        准备特征和标签

        策略:
        1. 找数值列作为特征
        2. 找分类列 (或查询中提到的列) 作为标签
        3. 返回 X, y, feature_names
        """
        # 找数值列
        numeric_cols = []
        for h in headers:
            values = []
            invalid_value = False
            for row in rows:
                raw = str(row.get(h, "")).strip().replace(",", "")
                if not raw or raw.casefold() in {"na", "n/a", "nan", "null", "none", "-"}:
                    invalid_value = True
                    break
                try:
                    values.append(float(raw))
                except (ValueError, TypeError):
                    invalid_value = True
                    break
            if len(values) >= 10 and not invalid_value:
                numeric_cols.append(h)

        if not numeric_cols:
            raise ValueError("TabICL could not identify a fully numeric feature column in the supplied table.")

        # 找标签列
        label_col = target if target in headers else None
        if label_col is None:
            raise ValueError("TabICL requires an explicit target column; automatic label-column guessing is disabled.")

        # 构建特征矩阵 X
        if feature_columns:
            invalid_features = [name for name in feature_columns if name not in numeric_cols]
            if invalid_features:
                raise ValueError(f"Configured feature columns are not fully numeric: {invalid_features}.")
            feature_cols = [name for name in feature_columns if name != label_col]
        else:
            feature_cols = [h for h in numeric_cols if h != label_col]
        if not feature_cols and not feature_columns:
            feature_cols = numeric_cols
        if not feature_cols:
            raise ValueError("TabICL has no configured numeric feature columns.")

        X = []
        y = []
        for row_index, r in enumerate(rows):
            try:
                features = []
                for h in feature_cols:
                    val = r.get(h, "")
                    if (val is None or not str(val).strip()
                            or str(val).strip().casefold() in {"na", "n/a", "nan", "null", "none", "-"}):
                        raise ValueError(f"Missing feature value in column {h!r}.")
                    else:
                        features.append(float(str(val).replace(",", "")))

                if label_col:
                    raw_target = r.get(label_col, "")
                    if task == "regression":
                        if raw_target is None or not str(raw_target).strip():
                            raise ValueError(f"Missing regression target in column {label_col!r}.")
                        y.append(float(str(raw_target).replace(",", "").strip()))
                    else:
                        if raw_target is None or not str(raw_target).strip():
                            raise ValueError(f"Missing classification target in column {label_col!r}.")
                        y.append(raw_target)
                X.append(features)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid TabICL data at row {row_index + 2}: {exc}") from exc

        if not X:
            raise ValueError("TabICL input contains no valid rows.")

        # Keep numeric regression targets continuous. Encoding them as class
        # IDs changes the target scale and makes regression metrics meaningless.
        y_encoded = None
        if y and label_col:
            if task == "regression":
                y_encoded = np.asarray(y, dtype=np.float32)
            else:
                unique_labels = list(set(y))
                label_map = {v: i for i, v in enumerate(unique_labels)}
                y_encoded = [label_map[v] for v in y]

        if y_encoded is None or len(y_encoded) != len(X):
            raise ValueError("TabICL target encoding did not cover every input row.")

        return np.array(X), (
            np.asarray(y_encoded) if y_encoded is not None and len(y_encoded) else None
        ), feature_cols

    @staticmethod
    def _explicit_target(query: str, target: str, headers: list[str]) -> str:
        """Resolve a real header from a target field or the original query.

        Planner target fields are sometimes prose descriptions rather than
        exact column names. Accept one only when it matches a known header;
        otherwise recover the explicit column from the preserved request.
        """
        target = str(target or "").strip().strip("`'\" .,;:!?()[]{}")
        if target in headers:
            return target
        if target and headers:
            for header in sorted(headers, key=len, reverse=True):
                if header.casefold() in target.casefold():
                    return header
        for header in sorted(headers, key=len, reverse=True):
            marker = rf"(?:target(?:\s+column)?|label(?:\s+column)?|预测目标列|预测目标|目标列)\s*(?:=|:|is)?\s*[`'\"]?{re.escape(header)}(?![a-zA-Z0-9_])"
            if re.search(marker, query, flags=re.IGNORECASE):
                return header
        # Headerless prefilter used by execute(): extract only the value
        # immediately following an explicit target marker from user text.
        match = re.search(
            r"(?:target(?:\s+column)?|label(?:\s+column)?|预测目标列|预测目标|目标列)\s*(?:=|:|is)?\s*[`'\"]?([\w.-]+)",
            query,
            flags=re.IGNORECASE,
        )
        if match:
            candidate = match.group(1).strip("`'\" .,;:!?()[]{}")
            if not headers or candidate in headers:
                return candidate
        return ""

    @staticmethod
    def _summarize_results(results: list[dict], query: str) -> str:
        """汇总预测结果 — 只报告成功预测（失败是噪声，不写入摘要）"""
        successes = []
        for r in results:
            result = r.get("result", {})
            fname = Path(r["file"]).name
            if isinstance(result, dict):
                task = result.get("task", "unknown")
                if task == "classification":
                    acc = result.get("accuracy", 0)
                    n_classes = result.get("num_classes", "?")
                    n_test = len(result.get("true_values", []))
                    preds = result.get("predictions", [])[:5]
                    pos_entities = result.get("pred_positive_entities", [])
                    label_col = result.get("label_col", "target")
                    summary = f"{fname}: 分类准确率 {acc:.1%} ({n_classes} 类, {n_test}测试样本, 标签={label_col}"
                    if pos_entities:
                        summary += f", 预测为高参与的学校: {', '.join(pos_entities[:10])}"
                    summary += ")"
                    successes.append(summary)
                elif task == "regression":
                    mse = result.get("mse", 0)
                    n_test = len(result.get("true_values", []))
                    preds = result.get("predictions", [])[:5]
                    actuals = result.get("true_values", [])[:5]
                    pairs = ", ".join(
                        f"{float(pred):.3f}/{float(actual):.3f}"
                        for pred, actual in zip(preds, actuals)
                    )
                    summary = (
                        f"{fname}: 回归 MSE={mse:.4f} ({n_test}测试样本, 前5预测/实际={pairs})"
                    )
                    if "scenario_prediction" in result:
                        summary += (
                            f", baseline={result['baseline_prediction']:.4f}"
                            f", scenario={result['scenario_prediction']:.4f}"
                            f", delta={result['scenario_delta']:+.4f}"
                        )
                    successes.append(summary)

        if successes:
            return "TabICL 预测完成: " + "; ".join(successes)
        return "TabICL 预测完成: 未找到有效标签列"

