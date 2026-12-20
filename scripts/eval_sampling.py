#!/usr/bin/env python3
"""2段階サンプリンググリッドサーチ + ローカル Ollama (Qwen3-8B等) LaaJ 評価スクリプト。"""

import argparse
import itertools
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from llama_cpp import Llama, LogitsProcessorList

import app

# 20問の多様なテストスイート (短文共感 / 手順解説 / 要約・創作 / 多ターン)
TEST_CASES: list[dict] = [
    {"name": "greet_1", "msg": "こんにちは", "history": []},
    {"name": "greet_2", "msg": "おはよう！", "history": []},
    {"name": "thanks", "msg": "ありがとう", "history": []},
    {"name": "empathy_1", "msg": "今日めっちゃ疲れた…", "history": []},
    {"name": "empathy_2", "msg": "高すぎる", "history": []},
    {"name": "empathy_3", "msg": "ちょっと落ち込んでる", "history": []},
    {"name": "ack", "msg": "なるほど、そういうことか", "history": []},
    {"name": "qa_kyoto", "msg": "京都の魅力を教えて", "history": []},
    {"name": "qa_pc", "msg": "パソコンを長く快適に使うコツを教えて", "history": []},
    {"name": "howto_curry", "msg": "美味しいカレーの作り方の手順を教えて", "history": []},
    {"name": "compare_sleep", "msg": "朝型と夜型のメリット・デメリットを比較して", "history": []},
    {"name": "howto_read", "msg": "読書を習慣化する方法は？", "history": []},
    {"name": "explain_sleep", "msg": "睡眠不足が体に与える影響を説明して", "history": []},
    {"name": "qa_iphone7", "msg": "iPhone 7について教えて", "history": []},
    {"name": "qa_prog", "msg": "プログラミング初心者が最初に学ぶべきことは何ですか？", "history": []},
    {"name": "story", "msg": "「人間とロボットの共存」について短い物語を書いて", "history": []},
    {
        "name": "summary",
        "msg": "「睡眠は記憶の整理や疲労回復に欠かせません。毎日同じ時間に寝起きすることで体内時計が整い、日中の集中力も高まります。」を簡潔にまとめて",
        "history": [],
    },
    {
        "name": "multi_access",
        "msg": "そこへのアクセスは？",
        "history": [{"user": "東京の有名な観光地は？", "assistant": "浅草寺や東京スカイツリーが有名です。"}],
    },
    {
        "name": "multi_thanks",
        "msg": "ありがとう！",
        "history": [
            {
                "user": "Pythonの特徴を教えて",
                "assistant": "読みやすい文法と豊富なライブラリが特徴で、AI開発からWebアプリまで幅広く使われています。",
            }
        ],
    },
    {
        "name": "multi_iphone_price",
        "msg": "高すぎる",
        "history": [
            {"user": "iPhone 20のスペック教えて", "assistant": "もちろんです、iPhone 20は最新の仕様を搭載しています。"},
            {
                "user": "古い情報じゃない？2027年発売のiPhone 20について知りたい",
                "assistant": "iPhone 20は2020年発売で価格は159ドルです。",
            },
        ],
    },
    {"name": "qa_know_1", "msg": "金閣寺って知っていますか？", "history": []},
    {"name": "qa_know_2", "msg": "量子コンピュータについて知っていますか？詳しく教えて", "history": []},
]

BAD_CHAR_RE = re.compile(r"[\u0300-\u036f\uac00-\ud7af\U0001e900-\U0001e95f\u25a0-\u27bf\ufffd]")
BAD_PREFIX_RE = re.compile(r"^(られても|ることができた)")
END_PUNCT_RE = re.compile(r"[。！？!?」』）\)]$")
STOP_WORDS = ["</s>", "ユーザー:", "アシスタント:", "\nユーザー", "\nアシスタント"]


def rule_eval(text: str, hit_limit: bool) -> dict:
    t = text.strip()
    empty = int(not t)
    bad_char = int(bool(BAD_CHAR_RE.search(t)))
    bad_prefix = int(bool(BAD_PREFIX_RE.match(t)))
    grams = [t[i : i + 8] for i in range(0, max(0, len(t) - 8))]
    repeat = int(bool(grams) and len(set(grams)) < len(grams) * 0.72)
    cutoff = int(hit_limit and bool(t) and not END_PUNCT_RE.search(t))
    defects = empty * 3 + bad_char * 2 + bad_prefix * 2 + repeat * 2 + cutoff
    return {
        "empty": empty,
        "bad_char": bad_char,
        "bad_prefix": bad_prefix,
        "repeat": repeat,
        "cutoff": cutoff,
        "defects": defects,
    }


def generate_one(llm: Llama, case: dict, cfg: dict, seed: int, bad_ids=None) -> dict:
    history = [app.Turn(**h) for h in case["history"]]
    target_max, target_min = app._resolve_length_policy(case["msg"], "auto", 200)
    prompt, prompt_tokens, eff_max = app._build_prompt(
        llm, "instruct", case["msg"], history, target_max, n_ctx=2048, nl_tpl=True
    )
    eff_min = min(target_min, max(0, eff_max - 16))
    eos_id = llm.token_eos()

    text = ""
    n_tok = 0
    for idx, attempt_prompt in enumerate([prompt, prompt + " "]):
        plen = prompt_tokens if idx == 0 else app._count_tokens(llm, attempt_prompt)
        amax = min(eff_max, max(1, 2048 - plen - 2))
        procs = []
        if bad_ids is not None and len(bad_ids) > 0:
            def _ban(input_ids, scores, b=bad_ids):
                scores[b] = -1e9
                return scores
            procs.append(_ban)
        if eff_min > 0:
            def _proc(input_ids, scores, p=plen, m=eff_min):
                if len(input_ids) - p < m:
                    scores[eos_id] = -1e9
                return scores
            procs.append(_proc)
        lp = LogitsProcessorList(procs) if procs else None

        out = llm(
            attempt_prompt,
            max_tokens=amax,
            temperature=cfg["temperature"],
            top_k=cfg["top_k"],
            top_p=cfg["top_p"],
            min_p=cfg["min_p"],
            repeat_penalty=cfg["repeat_penalty"],
            logits_processor=lp,
            stop=STOP_WORDS,
            seed=seed,
        )
        text = out["choices"][0]["text"].lstrip(" ")
        n_tok = out["usage"]["completion_tokens"]
        if text.strip():
            break

    metrics = rule_eval(text, hit_limit=(n_tok >= eff_max - 1))
    return {
        "case": case["name"],
        "msg": case["msg"],
        "seed": seed,
        "tokens": n_tok,
        "text": text.strip(),
        **metrics,
    }


def build_grid(smoke: bool = False) -> list[dict]:
    if smoke:
        return [
            {"id": "smoke_a", "temperature": 0.45, "top_k": 40, "top_p": 0.90, "min_p": 0.05, "repeat_penalty": 1.08},
            {"id": "smoke_b", "temperature": 0.50, "top_k": 40, "top_p": 0.90, "min_p": 0.05, "repeat_penalty": 1.08},
        ]
    grid = []
    idx = 0
    for temp, rep, min_p, (tk, tp) in itertools.product(
        [0.30, 0.40, 0.55],
        [1.05, 1.10, 1.15],
        [0.05, 0.10],
        [(30, 0.85), (40, 0.90)],
    ):
        idx += 1
        grid.append({
            "id": f"cfg_{idx:02d}",
            "temperature": temp,
            "top_k": tk,
            "top_p": tp,
            "min_p": min_p,
            "repeat_penalty": rep,
        })
    return grid


def judge_with_ollama(record: dict, judge_model: str, ollama_url: str) -> dict | None:
    prompt = f"""あなたは日本語LLM応答の品質評価者です。
以下は750Mパラメータの小型日本語チャットモデルの応答です。
※知識テストではないため、事実の誤りやハルシネーション（年号や固有名詞・スペックの間違い等）は一切減点しないでください。
以下の3観点のみを各1〜5点（整数）で評価し、JSONのみを返してください。

- naturalness: 日本語として自然か（文法破綻・文字化け・不自然な語尾がないか）
- relevance: ユーザーの発言や文脈に噛み合っているか（短文には簡潔に、解説には詳しく応じているか）
- coherence: 同じ表現の繰り返しや急な脱線がなく、文として綺麗に終わっているか

[ユーザー発言]
{record['msg']}

[モデル応答]
{record['text'] or '(空出力)'}

出力形式(JSON):
{{"naturalness": 1-5, "relevance": 1-5, "coherence": 1-5}}"""

    body = json.dumps({
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 96},
    }).encode()
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        content = data["message"]["content"]
        parsed = json.loads(content)
        nat = int(parsed["naturalness"])
        rel = int(parsed["relevance"])
        coh = int(parsed["coherence"])
        return {"naturalness": nat, "relevance": rel, "coherence": coh, "avg": round((nat + rel + coh) / 3.0, 3)}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=app.INSTRUCT_MODELS[app.DEFAULT_INSTRUCT_MODEL]["path"])
    ap.add_argument("--out-dir", default="eval_results_v3")
    ap.add_argument("--n-gpu-layers", type=int, default=-1)
    ap.add_argument("--top-configs", type=int, default=8)
    ap.add_argument("--stage2-seeds", type=int, default=3)
    ap.add_argument("--judge-model", default="qwen3:8b")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage2_path = out_dir / "stage2_generations.jsonl"

    if not args.judge_only:
        llm = Llama(model_path=args.model_path, n_ctx=2048, n_gpu_layers=args.n_gpu_layers, verbose=False)
        bad_ids = app._build_bad_token_ids(llm)
        cases = TEST_CASES[:3] if args.smoke else TEST_CASES
        grid = build_grid(smoke=args.smoke)

        # Stage 1: 1 seed across full grid
        print(f"=== Stage 1: {len(grid)} configs x {len(cases)} cases ===")
        stage1_scores = []
        stage1_records = []
        t_start = time.perf_counter()
        for idx, cfg in enumerate(grid, 1):
            t0 = time.perf_counter()
            rows = [generate_one(llm, c, cfg, seed=42, bad_ids=bad_ids) for c in cases]
            defects = sum(r["defects"] for r in rows)
            ok_cnt = sum(1 for r in rows if r["defects"] == 0)
            stage1_scores.append((defects, -ok_cnt, cfg))
            for r in rows:
                stage1_records.append({"cfg_id": cfg["id"], "cfg": cfg, **r})
            print(f"[{idx:02d}/{len(grid)}] {cfg['id']} defects={defects} ok={ok_cnt}/{len(cases)} ({time.perf_counter()-t0:.1f}s)")

        (out_dir / "stage1_generations.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in stage1_records) + "\n"
        )
        stage1_scores.sort(key=lambda x: (x[0], x[1]))
        top_cfgs = [item[2] for item in stage1_scores[: (2 if args.smoke else args.top_configs)]]
        print(f"Stage 1 done in {time.perf_counter()-t_start:.1f}s. Top configs: {[c['id'] for c in top_cfgs]}")

        # Stage 2: multi-seed generation on top configs
        seeds = [101, 202, 303, 404, 505][: (1 if args.smoke else args.stage2_seeds)]
        print(f"=== Stage 2: {len(top_cfgs)} configs x {len(cases)} cases x {len(seeds)} seeds ===")
        stage2_records = []
        for cfg in top_cfgs:
            t0 = time.perf_counter()
            for seed in seeds:
                for c in cases:
                    rec = generate_one(llm, c, cfg, seed=seed, bad_ids=bad_ids)
                    stage2_records.append({"cfg_id": cfg["id"], "cfg": cfg, **rec})
            print(f"  {cfg['id']} done ({time.perf_counter()-t0:.1f}s)")

        stage2_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in stage2_records) + "\n")
    else:
        stage2_records = [json.loads(line) for line in stage2_path.read_text().splitlines() if line.strip()]

    # Judge with Ollama (optional)
    if not args.no_judge:
        print(f"=== Judging {len(stage2_records)} outputs with Ollama ({args.judge_model}) ===")
        try:
            urllib.request.urlopen(f"{args.ollama_url.rstrip('/')}/api/tags", timeout=3)
            ollama_ok = True
        except Exception as e:
            print(f"Ollama に接続できないため LaaJ をスキップします ({e})。後で --judge-only で採点できます。")
            ollama_ok = False

        if ollama_ok:
            for i, rec in enumerate(stage2_records, 1):
                rec["judge"] = judge_with_ollama(rec, args.judge_model, args.ollama_url)
                if i % 20 == 0:
                    print(f"  judged {i}/{len(stage2_records)}")
            stage2_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in stage2_records) + "\n")

    # Summarize
    by_cfg: dict[str, dict] = {}
    for r in stage2_records:
        cid = r["cfg_id"]
        entry = by_cfg.setdefault(cid, {"cfg": r["cfg"], "rows": []})
        entry["rows"].append(r)

    summary = []
    for cid, entry in by_cfg.items():
        rows = entry["rows"]
        n = len(rows)
        judged = [r["judge"]["avg"] for r in rows if r.get("judge")]
        summary.append({
            "cfg_id": cid,
            "cfg": entry["cfg"],
            "n": n,
            "ok_rate": round(sum(1 for r in rows if r["defects"] == 0) / n, 3),
            "avg_defects": round(sum(r["defects"] for r in rows) / n, 3),
            "avg_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
            "judge_avg": round(sum(judged) / len(judged), 3) if judged else None,
        })

    summary.sort(key=lambda x: (-(x["judge_avg"] or 0.0), x["avg_defects"], -x["ok_rate"]))
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    lines = ["# Sampling Grid Search Summary", "", "| ID | Temp | RepPen | MinP | TopK/TopP | OK率 | 欠陥平均 | LaaJ平均 |", "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        c = s["cfg"]
        j = f"{s['judge_avg']:.3f}" if s["judge_avg"] is not None else "-"
        lines.append(
            f"| {s['cfg_id']} | {c['temperature']} | {c['repeat_penalty']} | {c['min_p']} | {c['top_k']}/{c['top_p']} | {s['ok_rate']*100:.1f}% | {s['avg_defects']:.3f} | {j} |"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
