#!/usr/bin/env python3
"""MLX-LM (Apple Silicon 4-bit) を用いたローカル LaaJ 採点スクリプト。"""

import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


def parse_scores(raw: str) -> dict | None:
    m = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        nat = max(1, min(5, int(obj["naturalness"])))
        rel = max(1, min(5, int(obj["relevance"])))
        coh = max(1, min(5, int(obj["coherence"])))
        return {
            "naturalness": nat,
            "relevance": rel,
            "coherence": coh,
            "avg": round((nat + rel + coh) / 3.0, 3),
        }
    except Exception:
        return None


def judge_one(model, tokenizer, sampler, msg: str, ans: str) -> dict | None:
    user_prompt = f"""あなたは日本語LLM応答の品質評価者です。
以下は750Mパラメータの小型日本語チャットモデルの応答です。
※知識テストではないため、事実の誤りやハルシネーション（年号や固有名詞・スペックの間違い等）は一切減点しないでください。
以下の3観点のみを各1〜5点（整数）で評価し、JSONのみを返してください。

- naturalness: 日本語として自然か（文法破綻・文字化け・不自然な語尾がないか）
- relevance: ユーザーの発言や文脈に噛み合っているか（オウム返しせず、短文には簡潔に、解説には詳しく応じているか）
- coherence: 同じ表現の繰り返しや一人芝居（自分で質問して「いいえ、〜」等と自問自答し続けること）・急な脱線がなく、文として綺麗に終わっているか

[ユーザー発言]
{msg}

[モデル応答]
{ans or '(空出力)'}

出力形式(JSONのみ):
{{"naturalness": 1-5, "relevance": 1-5, "coherence": 1-5}}"""

    messages = [{"role": "user", "content": user_prompt}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    raw = generate(model=model, tokenizer=tokenizer, prompt=prompt, max_tokens=64, sampler=sampler, verbose=False)
    return parse_scores(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="eval_results")
    ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    print(f"Loading judge model: {args.model} ...")
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.0)

    if args.smoke:
        res = judge_one(model, tokenizer, sampler, "こんにちは", "こんにちは！何かお手伝いできることはありますか？")
        print("SMOKE_JUDGE_RESULT:", res)
        assert res is not None and res["avg"] >= 3.0
        return

    out_dir = Path(args.out_dir)
    stage2_path = out_dir / "stage2_generations.jsonl"
    records = [json.loads(line) for line in stage2_path.read_text().splitlines() if line.strip()]
    print(f"Judging {len(records)} responses ...")

    t0 = time.perf_counter()
    for idx, rec in enumerate(records, 1):
        rec["judge"] = judge_one(model, tokenizer, sampler, rec["msg"], rec["text"])
        if idx % 20 == 0 or idx == len(records):
            print(f"[Judge] {idx}/{len(records)} done ({time.perf_counter() - t0:.1f}s)")

    stage2_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")

    by_cfg: dict[str, dict] = {}
    for r in records:
        cid = r["cfg_id"]
        entry = by_cfg.setdefault(cid, {"cfg": r["cfg"], "rows": []})
        entry["rows"].append(r)

    summary = []
    for cid, entry in by_cfg.items():
        rows = entry["rows"]
        n = len(rows)
        judged = [r["judge"] for r in rows if r.get("judge")]
        summary.append({
            "cfg_id": cid,
            "cfg": entry["cfg"],
            "n": n,
            "ok_rate": round(sum(1 for r in rows if r["defects"] == 0) / n, 3),
            "avg_defects": round(sum(r["defects"] for r in rows) / n, 3),
            "naturalness": round(sum(j["naturalness"] for j in judged) / len(judged), 3) if judged else None,
            "relevance": round(sum(j["relevance"] for j in judged) / len(judged), 3) if judged else None,
            "coherence": round(sum(j["coherence"] for j in judged) / len(judged), 3) if judged else None,
            "judge_avg": round(sum(j["avg"] for j in judged) / len(judged), 3) if judged else None,
        })

    summary.sort(key=lambda x: (-(x["judge_avg"] or 0.0), x["avg_defects"], -x["ok_rate"]))
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# Sampling Grid Search + MLX LaaJ Summary",
        "",
        "| ID | Temp | RepPen | MinP | TopK/TopP | OK率 | 欠陥平均 | Nat | Rel | Coh | LaaJ平均 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        c = s["cfg"]
        fmt = lambda v: f"{v:.3f}" if v is not None else "-"
        lines.append(
            f"| {s['cfg_id']} | {c['temperature']} | {c['repeat_penalty']} | {c['min_p']} | {c['top_k']}/{c['top_p']} | "
            f"{s['ok_rate']*100:.1f}% | {s['avg_defects']:.3f} | {fmt(s['naturalness'])} | {fmt(s['relevance'])} | {fmt(s['coherence'])} | {fmt(s['judge_avg'])} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
