"""Two-Stage Framework: 3x parallel recall scan + single adjudication pass."""

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts
from llm_client import call_llm, call_llm_parallel, MODEL

DATA_PATH = Path(__file__).resolve().parent / "data" / "MEDEC-Partl-DataSet-with-ErrorType.csv"
DATA_DIR = Path(__file__).resolve().parent / "data"
SEED = 42


def build_auditor_dict(results_list: list[dict]) -> dict:
    auditor_dict = {}
    for i in range(3):
        key = f"AUDITOR{i + 1} Report"
        auditor_dict[key] = results_list[i] if i < len(results_list) else []
    return auditor_dict


def parse_decide_result(result: dict) -> dict:
    error = result.get("identified_error") or {}
    return {
        "pred_has_error": result.get("has_error", False),
        "pred_error_type": error.get("error_type", ""),
        "pred_original_sentence": error.get("original_sentence", ""),
        "pred_corrected_sentence": error.get("corrected_sentence", ""),
        "pred_final_analysis": result.get("final_analysis", ""),
    }


def load_done_ids(output_path: Path) -> set:
    if not output_path.exists():
        return set()
    try:
        df = pd.read_csv(output_path)
        return set(df["Text ID"].astype(str))
    except Exception:
        return set()


def process_row(i: int, total: int, row: pd.Series) -> dict | None:
    text_id = str(row["Text ID"])
    clinical_note = row["Text"]
    print(f"[{i}/{total}] {text_id}")

    try:
        # Stage 1: 3x parallel recall scan
        print(f"  Stage 1: running 3 auditors in parallel ...", end=" ", flush=True)
        recall_prompt = prompts.PROMPT_RECALL.format(CLINICAL_NOTE=clinical_note)
        recall_results = call_llm_parallel(recall_prompt, n=3)
        print("done")

        # Assemble auditor report
        auditor_dict = build_auditor_dict(recall_results)
        auditor_json_str = json.dumps(auditor_dict, indent=2, ensure_ascii=False)

        # Stage 2: adjudication
        print(f"  Stage 2: chief physician adjudication ...", end=" ", flush=True)
        decide_prompt = prompts.PROMPT_DECIDE.format(
            CLINICAL_NOTE=clinical_note,
            AUDITOR_JSON_OUTPUT=auditor_json_str,
        )
        decide_result = call_llm(decide_prompt)
        parsed = parse_decide_result(decide_result)
        print(f"has_error={parsed['pred_has_error']}")

        out = {"Model": MODEL}
        out.update(row.to_dict())
        out["auditor_reports"] = auditor_json_str
        out.update(parsed)
        return out
    except Exception as e:
        print(f"  FAILED: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=10)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=3,
                        help="Number of concurrent rows to process (default: 3)")
    args = parser.parse_args()

    df = pd.read_csv(DATA_PATH)
    if not args.all:
        df = df.sample(n=min(args.sample, len(df)), random_state=SEED).reset_index(drop=True)

    output_path = DATA_DIR / f"results_two_stage_{MODEL}.csv"
    done_ids = load_done_ids(output_path)
    pending = [(i, row) for i, row in df.iterrows() if str(row["Text ID"]) not in done_ids]

    print(f"Model: {MODEL}")
    print(f"Total: {len(df)}, Already done: {len(done_ids)}, Pending: {len(pending)}")

    if not pending:
        print("All rows already processed.")
        return

    # Build CSV header from first row
    sample_out = {"Model": MODEL}
    sample_out.update(df.iloc[0].to_dict())
    sample_out["auditor_reports"] = ""
    sample_out.update(parse_decide_result({}))
    fieldnames = list(sample_out.keys())

    write_header = not output_path.exists() or len(done_ids) == 0
    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(process_row, idx + 1, len(df), row): idx
                for idx, row in pending
            }
            for fut in as_completed(futures):
                result = fut.result()
                if result is not None:
                    writer.writerow(result)
                    f.flush()

    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()