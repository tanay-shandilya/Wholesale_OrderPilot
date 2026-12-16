import json
from pathlib import Path
from typing import Any, Dict, List
from langchain_core.messages import ToolMessage
from src.graph.workflow import build_graph

EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_eval.json"


def load_eval_cases() -> List[Dict[str, Any]]:
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Supports either a top-level list or {"cases": [...]}
    return data if isinstance(data, list) else data.get("cases", [])


def extract_tool_outputs(messages: list) -> List[Any]:
    outputs = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            try:
                outputs.append(json.loads(msg.content))
            except (json.JSONDecodeError, TypeError):
                outputs.append(msg.content)
    return outputs


def normalize_num_str(val: float) -> List[str]:
    """Generates formatted variants (e.g., 108937.5, 108,937.5, 108937.50) for text matching."""
    variants = {str(val), f"{val:,.2f}", f"{val:,.1f}"}
    if float(val).is_integer():
        int_val = int(val)
        variants.update({str(int_val), f"{int_val:,}"})
    return list(variants)


def evaluate_case(graph, case: Dict[str, Any], thread_id: str) -> Dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [("user", case["query"])]}, config=config)

    messages = result["messages"]
    final_text = messages[-1].content
    tool_outputs = extract_tool_outputs(messages)
    errors = []

    expected = case.get("expected", {})

    # 1. Check expected SKU ID in final answer
    if "sku_id" in expected and expected["sku_id"]:
        if expected["sku_id"].lower() not in final_text.lower():
            errors.append(f"Missing expected sku_id: {expected['sku_id']}")

    # 2. Check numeric fields against ToolMessage JSON or final text
    numeric_fields = [
        "quantity",
        "unit_price",
        "gst_rate_pct",
        "taxable_value",
        "gst_amount",
        "total_payable",
    ]
    quote_dicts = [
        out for out in tool_outputs if isinstance(out, dict) and out.get("status") == "valid_quote"
    ]

    for field in numeric_fields:
        if field not in expected or expected[field] is None:
            continue
        exp_val = expected[field]
        if quote_dicts:
            actual_val = quote_dicts[-1].get(field)
            if actual_val != exp_val:
                errors.append(f"Tool mismatch on {field}: expected {exp_val}, got {actual_val}")
        else:
            # Fallback: check formatted number presence in final text
            if not any(v in final_text for v in normalize_num_str(exp_val)):
                errors.append(f"Missing expected {field}={exp_val} in response")

    # 3. Check must_not list (strict negative check)
    for forbidden in case.get("must_not", []):
        if forbidden.lower() in final_text.lower():
            errors.append(f"Forbidden term present: '{forbidden}'")

    return {
        "case_id": case.get("case_id"),
        "title": case.get("title"),
        "passed": len(errors) == 0,
        "errors": errors,
        "final_text": final_text,
    }


def main():
    cases = load_eval_cases()
    cases_by_id = {c["case_id"]: c for c in cases if "case_id" in c}
    graph = build_graph(with_memory=True)

    passed_count = 0
    for idx, case in enumerate(cases, start=1):
        # If this case is paired with a prior turn, run the prior turn on the same thread first
        thread_id = f"eval-thread-{case.get('case_id', idx)}"
        pair_id = case.get("pair_with")
        if pair_id and pair_id in cases_by_id:
            graph.invoke(
                {"messages": [("user", cases_by_id[pair_id]["query"])]},
                config={"configurable": {"thread_id": thread_id}},
            )

        res = evaluate_case(graph, case, thread_id=thread_id)
        status_icon = "✅ PASS" if res["passed"] else "❌ FAIL"
        print(f"{status_icon} | {res['case_id']}: {res['title']}")
        if not res["passed"]:
            for err in res["errors"]:
                print(f"    -> {err}")
        else:
            passed_count += 1

    print(f"\n{'='*50}\nSUMMARY: {passed_count}/{len(cases)} cases passed.\n{'='*50}")


if __name__ == "__main__":
    main()