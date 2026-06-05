"""Evaluate prediction results against ground-truth labels.

Metrics produced:
  - Detection Accuracy:      overall accuracy of error existence prediction
  - Localization Accuracy:   overall accuracy including sentence overlap check
  - Precision of Loc.:       precision on error-present cases for localization
  - Recall of Loc.:          recall on error-present cases for localization
  - F1-score:                harmonic mean of precision and recall
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_client import call_llm

PROMPT_OVERLAP = """You are a medical text comparison expert.

Determine whether the following two sentences refer to the **same medical statement** (i.e., they overlap in meaning — one may be a paraphrase, substring, or partial match of the other).

Sentence A (Ground Truth):
{SENTENCE_A}

Sentence B (Model Prediction):
{SENTENCE_B}

Output strictly in JSON:
{{"overlap": true/false, "reason": "brief explanation"}}
"""

SRC_DIR = Path(__file__).resolve().parent


def check_sentence_overlap(gt_sentence: str, pred_sentence: str) -> bool:
    """Use LLM to judge whether two error sentences overlap semantically."""
    gt = str(gt_sentence).strip()
    pred = str(pred_sentence).strip()
    if not gt or not pred or gt == "nan" or pred == "nan":
        return False
    # Fast path: substring match
    if gt in pred or pred in gt:
        return True
    prompt = PROMPT_OVERLAP.format(SENTENCE_A=gt, SENTENCE_B=pred)
    result = call_llm(prompt)
    return bool(result.get("overlap", False))


def evaluate(df: pd.DataFrame, workers: int = 5) -> dict:
    n = len(df)

    # Classify each row and collect TP-candidates that need LLM overlap check
    row_types = {}  # index -> "TN" | "FP" | "FN" | "TP_check"
    tp_check_args = {}  # index -> (gt_sentence, pred_sentence)

    for i, row in df.iterrows():
        gt_flag = int(row["Error Flag"])
        pred_flag = 1 if bool(row["pred_has_error"]) else 0

        if gt_flag == 0 and pred_flag == 0:
            row_types[i] = "TN"
        elif gt_flag == 0 and pred_flag == 1:
            row_types[i] = "FP"
        elif gt_flag == 1 and pred_flag == 0:
            row_types[i] = "FN"
        else:
            gt_sentence = str(row.get("Error Sentence", ""))
            pred_sentence = str(row.get("pred_original_sentence", ""))
            # Fast path: substring match (no LLM needed)
            gt_s = gt_sentence.strip()
            pred_s = pred_sentence.strip()
            if (gt_s and pred_s and gt_s != "nan" and pred_s != "nan"
                    and (gt_s in pred_s or pred_s in gt_s)):
                row_types[i] = "TP"
            else:
                row_types[i] = "TP_check"
                tp_check_args[i] = (gt_sentence, pred_sentence)

    # Run LLM overlap checks concurrently
    overlap_results = {}
    if tp_check_args:
        print(f"  Running {len(tp_check_args)} LLM overlap checks ({workers} workers) ...",
              flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(check_sentence_overlap, gt_s, pred_s): idx
                for idx, (gt_s, pred_s) in tp_check_args.items()
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                text_id = str(df.loc[idx, "Text ID"])
                try:
                    overlap = fut.result()
                    overlap_results[idx] = overlap
                    print(f"    [{text_id}] overlap={overlap}")
                except Exception as e:
                    overlap_results[idx] = False
                    print(f"    [{text_id}] overlap check FAILED: {e}")

    # Compute metrics
    detection_correct = 0
    localization_correct = 0
    tp = 0
    fp = 0
    fn = 0

    for i, row in df.iterrows():
        gt_flag = int(row["Error Flag"])
        pred_flag = 1 if bool(row["pred_has_error"]) else 0
        text_id = str(row["Text ID"])

        if gt_flag == pred_flag:
            detection_correct += 1

        rtype = row_types[i]
        if rtype == "TN":
            localization_correct += 1
        elif rtype == "FP":
            fp += 1
        elif rtype == "FN":
            fn += 1
        elif rtype == "TP":
            localization_correct += 1
            tp += 1
        elif rtype == "TP_check":
            if overlap_results.get(i, False):
                localization_correct += 1
                tp += 1
            else:
                fp += 1

        print(f"  [{i + 1}/{n}] {text_id}: gt={gt_flag}, pred={pred_flag}, type={rtype}"
              + (f", overlap={overlap_results.get(i)}" if rtype == "TP_check" else ""))

    detection_acc = detection_correct / n if n else 0
    localization_acc = localization_correct / n if n else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "Total Samples": n,
        "Detection Accuracy": round(detection_acc, 4),
        "Localization Accuracy": round(localization_acc, 4),
        "Precision of Localization": round(precision, 4),
        "Recall of Localization": round(recall, 4),
        "F1-score": round(f1, 4),
        "TP": tp,
        "FP": fp,
        "FN": fn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="One or more results CSV files")
    parser.add_argument("-o", "--output", default="src/data/eval_results.csv",
                        help="Output CSV path (default: src/data/eval_results.csv)")
    parser.add_argument("--workers", type=int, default=5,
                        help="Concurrent LLM overlap checks (default: 5)")
    args = parser.parse_args()

    all_metrics = []
    for path_str in args.inputs:
        input_path = Path(path_str)
        df = pd.read_csv(input_path)
        label = input_path.stem.replace("results_", "")
        print(f"\n{'=' * 50}")
        print(f"Evaluating [{label}] — {len(df)} rows from {input_path.name}")
        print("=" * 50)

        metrics = evaluate(df, workers=args.workers)
        model_name = df["Model"].iloc[0] if "Model" in df.columns else "unknown"
        metrics = {"Model": model_name, "Experiment": label, **metrics}

        print(f"\n--- {label} ---")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        all_metrics.append(metrics)

    output_path = Path(args.output)
    pd.DataFrame(all_metrics).to_csv(output_path, index=False)
    print(f"\nAll results written to {output_path}")


if __name__ == "__main__":
    main()