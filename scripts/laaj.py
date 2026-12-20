import argparse
import gc
import json
import os
import re
import sys
import time
from collections import defaultdict

import sentencepiece as spm
import torch
import yaml

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, ROOT_DIR)

from archs.baseline.model import build_model

TOKENIZER_PATH = os.path.join(ROOT_DIR, "data/tokenizer/tokenizer.model")
CONFIG_PATH = os.path.join(ROOT_DIR, "archs/baseline/param.yaml")
DEFAULT_BENCH = os.path.join(ROOT_DIR, "data/benchmarks/laaj_50_ja.jsonl")


def build_prompt_ids(item: dict, sp: spm.SentencePieceProcessor) -> list[int]:
    eos_id = sp.eos_id()
    ids: list[int] = []
    history = item.get("history") or []
    for i in range(0, len(history) - 1, 2):
        u = history[i]["content"]
        a = history[i + 1]["content"]
        ids.extend(sp.encode(f"ユーザー: {u}\nアシスタント: ", out_type=int))
        ids.extend(sp.encode(a, out_type=int) + [eos_id])
    ids.extend(sp.encode(f"ユーザー: {item['prompt']}\nアシスタント: ", out_type=int))
    return ids


@torch.no_grad()
def run_candidate_inference(
    model_name: str,
    checkpoint_path: str,
    items: list[dict],
    max_new_tokens: int = 180,
    temperature: float = 0.0,
    repetition_penalty: float = 1.05,
) -> list[str]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    params = config[model_name]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = build_model(params).to(device=device, dtype=dtype)

    try:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "model" in state:
            state = state["model"]
    state = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[WARN] Candidate load: missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    eos_id = sp.eos_id()
    answers: list[str] = []

    t0 = time.perf_counter()
    for idx, item in enumerate(items, 1):
        prompt_ids = build_prompt_ids(item, sp)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=40,
            top_p=0.9,
            repetition_penalty=repetition_penalty,
            eos_id=eos_id,
            max_cache_len=None,
        )
        gen = out[0, len(prompt_ids):].tolist()
        if eos_id in gen:
            gen = gen[: gen.index(eos_id)]
        ans = sp.decode(gen).strip()
        answers.append(ans)
        if idx % 10 == 0 or idx == len(items):
            print(f"[Candidate] {idx}/{len(items)} done ({time.perf_counter() - t0:.1f}s)")

    del model, state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answers


def format_conversation_for_judge(item: dict) -> str:
    lines = []
    for msg in item.get("history") or []:
        role = "ユーザー" if msg["role"] == "user" else "アシスタント"
        lines.append(f"{role}: {msg['content']}")
    lines.append(f"ユーザー: {item['prompt']}")
    return "\n".join(lines)


def parse_judge_json(raw: str) -> tuple[int, str]:
    raw_s = raw.strip()
    m = re.search(r"\{.*\}", raw_s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            score = 1 if int(obj.get("score", 0)) == 1 else 0
            reason = str(obj.get("reason", "")).strip()
            return score, reason
        except Exception:
            pass
    m2 = re.search(r'"?score"?\s*[:=]\s*([01])', raw_s)
    if m2:
        return int(m2.group(1)), raw_s[:120]
    return 0, f"parse_error: {raw_s[:120]}"


@torch.no_grad()
def run_qwen_judge(
    judge_model_id: str,
    items: list[dict],
    answers: list[str],
) -> list[dict]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"\nLoading Judge model (4-bit NF4): {judge_model_id} ...")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(judge_model_id)
    judge_model = AutoModelForCausalLM.from_pretrained(
        judge_model_id,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    judge_model.eval()
    print("Judge model loaded!")

    sys_prompt = (
        "あなたは厳格で公正な日本語AIモデルの採点者です。"
        "与えられた【質問】【採点基準】【モデルの回答】を比較し、"
        "モデルの回答が採点基準を満たしていれば score=1、満たしていなければ score=0 と判定してください。\n"
        "出力は必ず次のJSON形式のみとし、前後に余計な説明を一切書かないでください：\n"
        '{"score": 0または1, "reason": "20〜40文字程度の簡潔な理由"}'
    )

    results = []
    t0 = time.perf_counter()
    for idx, (item, ans) in enumerate(zip(items, answers), 1):
        conv = format_conversation_for_judge(item)
        user_msg = (
            f"【質問】\n{conv}\n\n"
            f"【採点基準】\n{item['rubric']}\n\n"
            f"【モデルの回答】\n{ans if ans else '(空の回答)'}"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(text, return_tensors="pt").to(judge_model.device)
        out = judge_model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        score, reason = parse_judge_json(gen_text)
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "history": item.get("history") or [],
                "rubric": item["rubric"],
                "answer": ans,
                "score": score,
                "reason": reason,
            }
        )
        if idx % 10 == 0 or idx == len(items):
            cur = sum(r["score"] for r in results)
            print(f"[Judge] {idx}/{len(items)} done | running score={cur}/{idx} ({time.perf_counter() - t0:.1f}s)")

    del judge_model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description="50-Question Deterministic LaaJ Evaluation")
    parser.add_argument("--model", type=str, default="tf_1_750M")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--bench", type=str, default=DEFAULT_BENCH)
    parser.add_argument("--judge", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--max_tokens", type=int, default=180)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    items = []
    with open(args.bench, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    print(f"=== LaaJ Evaluation: {os.path.basename(args.checkpoint)} ({len(items)} questions, temp={args.temperature}) ===")
    answers = run_candidate_inference(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        items=items,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )
    results = run_qwen_judge(args.judge, items, answers)

    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    for r in results:
        cat_total[r["category"]] += 1
        cat_correct[r["category"]] += r["score"]

    total_score = sum(r["score"] for r in results)
    summary = {
        "checkpoint": args.checkpoint,
        "model": args.model,
        "judge": args.judge,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "total_score": total_score,
        "total_questions": len(results),
        "accuracy": round(total_score / max(1, len(results)), 4),
        "by_category": {
            cat: {"score": cat_correct[cat], "total": cat_total[cat]}
            for cat in ["fact", "math", "logic", "coherence", "chat"]
            if cat in cat_total
        },
    }

    out_path = args.out
    if not out_path:
        stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        out_path = os.path.join(ROOT_DIR, f"artifacts/eval/laaj_{stem}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 55)
    print(f"📊 LaaJ Summary: {total_score} / {len(results)} ({summary['accuracy']*100:.1f}%)")
    for cat, st in summary["by_category"].items():
        print(f"  - {cat:<10}: {st['score']:>2} / {st['total']}")
    print(f"Saved report: {out_path}")
    print("=" * 55)


if __name__ == "__main__":
    main()
