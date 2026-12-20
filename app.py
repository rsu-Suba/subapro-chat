#!/usr/bin/env python3
"""
web_app/app.py
Dense 750M (Base / Instruct, 無量子化 FP16 GGUF) 公開用 Web チャットアプリ。
- FastAPI + SSE ストリーミング
- Base / Instruct モデルの 1 本ずつオンデマンド切替（Cloud Run 4GB RAM で余裕動作）
- 安全な AST 電卓 + JST 日時ツール補助（CUI harness.py と同等）
- IP ベース（X-Forwarded-For 対応）の 1 分 / 1 日チャット回数制限
"""

import ast
import asyncio
import datetime
import difflib
import hashlib
import hmac
import json
import operator
import os
import re
import threading
import time
import unicodedata
import urllib.request
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anyio
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from llama_cpp import Llama, LogitsProcessorList
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models")))
INSTRUCT_GGUF = os.getenv("INSTRUCT_GGUF", str(MODELS_DIR / "Dense_120M_ja_2k_instruct-f16.gguf"))
BASE_GGUF = os.getenv("BASE_GGUF", str(MODELS_DIR / "Dense_750M_ja-f16.gguf"))

INSTRUCT_MODELS = {
    "750m-2k": {
        "label": "750M High",
        "item_label": "High",
        "group": "750M",
        "group_note": "強力",
        "path": str(MODELS_DIR / "Dense_750M_ja_2k_instruct_v3-f16.gguf"),
        "n_ctx": 2048,
        "nl_tpl": True,
        "cost_weight": 3.5,
        "disabled": False,
    },
    "750m-2k-q8": {
        "label": "750M Medium",
        "item_label": "Medium",
        "group": "750M",
        "group_note": "詳しく",
        "path": str(MODELS_DIR / "Dense_750M_ja_2k_instruct_v3-q8_0.gguf"),
        "n_ctx": 2048,
        "nl_tpl": True,
        "cost_weight": 1.0,
        "disabled": False,
    },
    "750m-2k-q4": {
        "label": "750M Low",
        "item_label": "Low",
        "group": "750M",
        "group_note": "詳しく",
        "path": str(MODELS_DIR / "Dense_750M_ja_2k_instruct_v3-q4_k_m.gguf"),
        "n_ctx": 2048,
        "nl_tpl": True,
        "cost_weight": 0.6,
        "disabled": False,
    },
    "250m-2k": {
        "label": "250M High",
        "item_label": "High",
        "group": "250M",
        "group_note": "高速",
        "path": str(MODELS_DIR / "Dense_250M_ja_2k_instruct-f16.gguf"),
        "n_ctx": 2048,
        "nl_tpl": True,
        "cost_weight": 0.6,
        "disabled": False,
    },
    "250m-2k-q8": {
        "label": "250M Medium",
        "item_label": "Medium",
        "group": "250M",
        "group_note": "高速",
        "path": str(MODELS_DIR / "Dense_250M_ja_2k_instruct-q8_0.gguf"),
        "n_ctx": 2048,
        "nl_tpl": True,
        "cost_weight": 0.35,
        "disabled": False,
    },
    "250m-2k-q4": {
        "label": "250M Low",
        "item_label": "Low",
        "group": "250M",
        "group_note": "高速",
        "path": str(MODELS_DIR / "Dense_250M_ja_2k_instruct-q4_k_m.gguf"),
        "n_ctx": 2048,
        "nl_tpl": True,
        "cost_weight": 0.25,
        "disabled": False,
    },
}
DEFAULT_INSTRUCT_MODEL = "750m-2k-q8"

N_THREADS = int(os.getenv("LLAMA_THREADS", str(min(4, os.cpu_count() or 4))))
N_CTX = int(os.getenv("LLAMA_CTX", "2048"))
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
RATE_LIMIT_TOKENS_PER_DAY = int(os.getenv("RATE_LIMIT_TOKENS_PER_DAY", "20000"))
MAX_TURNS = int(os.getenv("MAX_TURNS", "3"))

TURNSTILE_SITE_KEY = os.getenv("TURNSTILE_SITE_KEY", "").strip()
TURNSTILE_SECRET_KEY = os.getenv("TURNSTILE_SECRET_KEY", "").strip()
TURNSTILE_ENABLED = bool(TURNSTILE_SITE_KEY and TURNSTILE_SECRET_KEY)
TURNSTILE_TTL_SECONDS = int(os.getenv("TURNSTILE_TTL_SECONDS", "86400"))
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip() or TURNSTILE_SECRET_KEY
_SESSION_COOKIE = "cf_verified"

JST = datetime.timezone(datetime.timedelta(hours=9))

# ---------------------------------------------------------------------------
# 1. 安全なツール補助 (AST 電卓 + JST 現在日時)
# ---------------------------------------------------------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(expr: str) -> float | None:
    expr = expr.replace("×", "*").replace("÷", "/").replace("＋", "+").replace("－", "-").replace("＝", "").replace("=", "").strip()
    if not re.fullmatch(r"[\d\.\+\-\*/\(\)\s%]+", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left, right = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 20:
                raise ValueError("exponent too large")
            if isinstance(n.op, ast.Div) and right == 0:
                raise ZeroDivisionError()
            return _SAFE_OPS[type(n.op)](left, right)
        raise ValueError("unsupported node")

    try:
        return _eval(node)
    except Exception:
        return None


def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6f}".rstrip("0").rstrip(".")


def try_math_assist(user_text: str) -> str | None:
    t = user_text.strip().translate(str.maketrans("０１２３４５６７８９．％＋－×÷＝？", "0123456789.%+-×÷=?"))

    m = re.search(r"(\d+(?:\.\d+)?)\s*は\s*(\d+(?:\.\d+)?)\s*の\s*(\d+(?:\.\d+)?)\s*%", t)
    if m:
        a, b, p = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if b != 0:
            actual = (a / b) * 100.0
            a_s, b_s, p_s, act_s = _fmt_num(a), _fmt_num(b), _fmt_num(p), _fmt_num(actual)
            if abs(actual - p) < 1e-6:
                return f"はい、そうです。{a_s} ÷ {b_s} × 100 = {act_s} なので、{a_s}は{b_s}の{act_s}%です。"
            return f"いいえ、違います。{a_s} ÷ {b_s} × 100 = {act_s} なので、{a_s}は{b_s}の{act_s}%です（{p_s}%ではありません）。"

    m = re.search(r"(\d+(?:\.\d+)?)\s*は\s*(\d+(?:\.\d+)?)\s*の\s*何\s*(?:%|パーセント)", t)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if b != 0:
            actual = (a / b) * 100.0
            return f"{_fmt_num(a)} ÷ {_fmt_num(b)} × 100 = {_fmt_num(actual)} なので、{_fmt_num(actual)}%です。"

    m = re.search(r"(\d+(?:\.\d+)?)\s*の\s*(\d+(?:\.\d+)?)\s*%\s*は", t)
    if m:
        b, p = float(m.group(1)), float(m.group(2))
        val = b * (p / 100.0)
        return f"{_fmt_num(b)} × {_fmt_num(p)}% = {_fmt_num(val)} です。"

    m = re.search(r"(-?\d+(?:\.\d+)?)\s*と\s*(-?\d+(?:\.\d+)?)\s*は\s*(?:どちら|どっち)が\s*(?:大き|でか|デカ)", t)
    if m:
        x_raw, y_raw = m.group(1), m.group(2)
        x, y = float(x_raw), float(y_raw)
        if x > y:
            return f"{x_raw} と {y_raw} を比べると、{x_raw} の方が大きいです。"
        elif y > x:
            return f"{x_raw} と {y_raw} を比べると、{y_raw} の方が大きいです。"
        return f"{x_raw} と {y_raw} は同じ大きさです。"

    expr_candidate = re.sub(r"^(?:次を)?(?:計算して|計算|求めて|答えを教えて|答えは)\s*[:：]?\s*", "", t)
    expr_candidate = re.sub(r"(?:はいくつ|を計算して|の答えは|の答え|ですか|は|\?|？)+$", "", expr_candidate).strip()
    if any(op in expr_candidate for op in ("+", "-", "*", "/", "×", "÷")) and len(expr_candidate) <= 48:
        val = _safe_eval_expr(expr_candidate)
        if val is not None:
            clean_expr = expr_candidate.rstrip("= ")
            return f"{clean_expr} = {_fmt_num(val)} です。"
    return None


def try_datetime_assist(user_text: str) -> str | None:
    t = user_text.strip()
    if len(t) > 30:
        return None
    now = datetime.datetime.now(JST)
    wd = ["月", "火", "水", "木", "金", "土", "日"][now.weekday()]
    if re.search(r"(?:今|現在).*(?:何時|時間|時刻)", t):
        return f"現在の時刻（日本時間）は {now.strftime('%H時%M分')} です。"
    if re.search(r"今日.*(?:何日|何曜日|日付)", t):
        return f"今日は {now.year}年{now.month}月{now.day}日（{wd}曜日）です。"
    return None


# ---------------------------------------------------------------------------
# 2. IP ベース レート制限 (1分あたり回数 / 1日あたり生成トークン数)
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, per_min: int, tokens_per_day: int):
        self.per_min = per_min
        self.tokens_per_day = tokens_per_day
        self._lock = threading.Lock()
        self._minute_hits: dict[str, deque[float]] = defaultdict(deque)
        self._global_minute_hits: deque[float] = deque()
        self._day_tokens: dict[str, tuple[str, int]] = {}

    def _effective_per_min_unlocked(self, global_hits: int) -> int:
        if global_hits >= 30:
            return min(self.per_min, 2)
        if global_hits >= 15:
            return min(self.per_min, max(2, self.per_min // 2))
        return self.per_min

    def _today_key(self) -> str:
        return datetime.datetime.now(JST).strftime("%Y-%m-%d")

    def _remaining_unlocked(self, ip: str, today: str) -> int:
        d, used = self._day_tokens.get(ip, (today, 0))
        if d != today:
            used = 0
        return max(0, self.tokens_per_day - used)

    def get_remaining(self, ip: str) -> int:
        today = self._today_key()
        with self._lock:
            return self._remaining_unlocked(ip, today)

    def check_start(self, ip: str) -> tuple[bool, str, int]:
        now = time.time()
        today = self._today_key()
        with self._lock:
            q = self._minute_hits[ip]
            while q and now - q[0] > 60.0:
                q.popleft()
            gq = self._global_minute_hits
            while gq and now - gq[0] > 60.0:
                gq.popleft()
            eff_per_min = self._effective_per_min_unlocked(len(gq))
            rem = self._remaining_unlocked(ip, today)
            if len(q) >= eff_per_min:
                prefix = "現在混雑中のため、" if eff_per_min < self.per_min else ""
                return False, f"{prefix}1分あたりの送信上限（{eff_per_min}回）に達しました。少し待ってから再度お試しください。", rem
            if rem <= 0:
                return False, f"本日のトークン上限（{self.tokens_per_day:,} tok）に達しました。明日またお試しください。", 0

            q.append(now)
            gq.append(now)
            return True, "", rem

    def consume_tokens(self, ip: str, tokens: int) -> int:
        today = self._today_key()
        with self._lock:
            d, used = self._day_tokens.get(ip, (today, 0))
            if d != today:
                used = 0
            used += max(0, tokens)
            self._day_tokens[ip] = (today, used)
            return max(0, self.tokens_per_day - used)


def get_client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# 2.5. Cloudflare Turnstile 初回検証 + 署名付きセッション Cookie
# ---------------------------------------------------------------------------
def _session_hmac_key() -> bytes:
    return hashlib.sha256(f"turnstile-session:{SESSION_SECRET}".encode()).digest()


def _sign_session(exp: int) -> str:
    sig = hmac.new(_session_hmac_key(), str(exp).encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _verify_session(cookie_val: str | None) -> bool:
    if not cookie_val or "." not in cookie_val:
        return False
    exp_str, sig = cookie_val.split(".", 1)
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    if exp <= int(time.time()):
        return False
    expected = hmac.new(_session_hmac_key(), exp_str.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def _verify_turnstile(token: str, remote_ip: str) -> bool:
    payload = json.dumps({
        "secret": TURNSTILE_SECRET_KEY,
        "response": token,
        "remoteip": remote_ip,
    }).encode()
    req = urllib.request.Request(
        "https://challenges.cloudflare.com/turnstile/v0/siteverify",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        return data.get("success") is True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 3. 単一モデル常駐マネージャ (Base / Instruct 0.06秒ホットスワップ)
# ---------------------------------------------------------------------------
def _is_garbage_char(c: str) -> bool:
    if c in "\t\n\r":
        return False
    o = ord(c)
    cat = unicodedata.category(c)
    if o < 0x20:
        return True
    if o == 0x7F or c == "\ufffd":
        return True
    if cat in ("Mn", "Mc", "Me") and o not in (0x3099, 0x309A, 0xFE0F):
        return True
    if cat in ("Cc", "Cf", "Cs", "Co", "Cn"):
        return True
    if (
        (0x0590 <= o <= 0x1FFF)
        or (0x2700 <= o <= 0x2FFF)
        or (0xA000 <= o <= 0xF8FF)
        or (0x10000 <= o <= 0x1F2FF)
        or (0x20000 <= o <= 0x3FFFF)
    ):
        return True
    return False


def _build_bad_token_ids(llm: Llama) -> np.ndarray:
    return np.array(
        [
            tid
            for tid in range(4, llm.n_vocab())
            if any(_is_garbage_char(c) for c in llm.detokenize([tid]).decode("utf-8", "replace"))
        ],
        dtype=np.int32,
    )


class ModelManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._async_lock: asyncio.Lock | None = None
        self._key: tuple[str, str] | None = None
        self._llm: Llama | None = None
        self._bad_ids: np.ndarray | None = None

    def resolve_instruct(self, model_id: str | None) -> tuple[str, dict]:
        mid = model_id if (model_id in INSTRUCT_MODELS and not INSTRUCT_MODELS[model_id].get("disabled")) else DEFAULT_INSTRUCT_MODEL
        cfg = INSTRUCT_MODELS[mid]
        if not os.path.exists(cfg["path"]):
            for k, v in INSTRUCT_MODELS.items():
                if not v.get("disabled") and os.path.exists(v["path"]):
                    return k, v
        return mid, cfg

    def is_loaded(self, mode: Literal["instruct", "base"], model_id: str | None = None) -> bool:
        if mode == "instruct":
            mid, _ = self.resolve_instruct(model_id)
            key = ("instruct", mid)
        else:
            key = ("base", "base")
        return self._key == key and self._llm is not None

    def get_model(self, mode: Literal["instruct", "base"], model_id: str | None = None) -> Llama:
        if mode == "instruct":
            mid, cfg = self.resolve_instruct(model_id)
            key = ("instruct", mid)
            path, n_ctx = cfg["path"], cfg["n_ctx"]
        else:
            key = ("base", "base")
            path, n_ctx = BASE_GGUF, N_CTX
        if self._key == key and self._llm is not None:
            return self._llm
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        if self._llm is not None:
            del self._llm
            self._llm = None
        self._llm = Llama(
            model_path=path,
            n_ctx=n_ctx,
            n_threads=N_THREADS,
            n_gpu_layers=0,
            verbose=False,
        )
        self._bad_ids = _build_bad_token_ids(self._llm)
        self._key = key
        return self._llm

    @property
    def bad_ids(self) -> np.ndarray | None:
        return self._bad_ids

    @property
    def lock(self) -> threading.Lock:
        return self._lock

    @property
    def async_lock(self) -> asyncio.Lock:
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        return self._async_lock


manager = ModelManager()
limiter = RateLimiter(RATE_LIMIT_PER_MIN, RATE_LIMIT_TOKENS_PER_DAY)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    async def _preload():
        try:
            async with manager.async_lock:
                await anyio.to_thread.run_sync(manager.get_model, "instruct", DEFAULT_INSTRUCT_MODEL)
        except Exception:
            pass

    task = asyncio.create_task(_preload())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Dense 750M ja Web Chat", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


_CONCISE_RE = re.compile(r"(短く|短い|簡潔|一言で|要約|まとめて)")
_DETAIL_RE = re.compile(
    r"(手順|やり方|方法|詳しく|教えて|解説|説明|比較|違い|理由|なぜ|どうすれば|スペック|メリット|デメリット|物語|小説|書いて|作って)"
)
_TOPIC_RE = re.compile(
    r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{1,}|[\u4e00-\u9faf\u30a1-\u30fc]{2,}(?=$|[^ぁ-ん]|[のがをにはとへでもや]))"
)
_STOP_TOPICS = {
    "魅力", "特徴", "比較", "違い", "理由", "方法", "手順", "コツ", "説明", "解説", "意味",
    "情報", "質問", "回答", "問題", "場合", "時間", "今日", "現在", "最初", "最後", "基本",
    "簡単", "具体", "おすすめ", "メリット", "デメリット", "スペック", "アクセス", "価格", "値段",
    "物語", "小説", "文章", "まとめ", "要約", "英語", "日本語", "翻訳",
}
_ANAPHORA_RE = re.compile(r"(比較|比べ|違い|どっち|どちら|それ|その|これ|さっき|メリット|デメリット|アクセス|値段|価格|原因|対策)")
_EXPLICIT_PAIR_RE = re.compile(r"[とや].+?(?:比較|比べ|違い|どっち|どちら)")


def _extract_topic(history: list["Turn"]) -> str | None:
    for turn in reversed(history):
        for cand in _TOPIC_RE.findall(turn.user):
            if cand not in _STOP_TOPICS:
                return cand
    return None


def _prepare_instruct_message(message: str, history: list["Turn"]) -> str:
    """多ターンで省略された直前の話題名詞を軽量に補う。"""
    m = message.strip()
    if history:
        topic = _extract_topic(history)
        if topic and topic not in m and _ANAPHORA_RE.search(m) and not _EXPLICIT_PAIR_RE.search(m):
            m = f"{topic}について、{m}"
    return m


def _resolve_length_policy(message: str, detail_mode: str, req_max_tokens: int) -> tuple[int, int]:
    """短文・要約チャットと手順・解説リクエストの (max_tokens, min_tokens) を決める。"""
    if detail_mode == "short":
        return min(req_max_tokens, 280), 0
    if detail_mode == "long":
        return max(req_max_tokens, 380), 16
    # auto
    text = message.strip()
    if _CONCISE_RE.search(text):
        return min(req_max_tokens, 280), 0
    if _DETAIL_RE.search(text) or len(text) >= 28:
        return max(req_max_tokens, 380), 16
    return min(req_max_tokens, 280), 0


def _count_tokens(llm: Llama, text: str) -> int:
    return len(llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))


def _is_similar_prompt(cur: str, prev: str) -> bool:
    a, b = cur.strip(), prev.strip()
    if len(a) < 4 or len(b) < 4:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.65


def _build_prompt(
    llm: Llama,
    mode: Literal["instruct", "base"],
    message: str,
    history: list["Turn"],
    max_gen_tokens: int,
    n_ctx: int = N_CTX,
    nl_tpl: bool = True,
) -> tuple[str, int, int]:
    """n_ctx に収まる範囲で直近履歴を詰め込み、(prompt, prompt_tokens, effective_max_tokens) を返す。"""
    if mode == "instruct":
        eff_history = [t for t in history if not _is_similar_prompt(message, t.user)]
        prepared = _prepare_instruct_message(message, eff_history)
        cur = f"ユーザー:\n{prepared}\nアシスタント:\n" if nl_tpl else f"ユーザー: {prepared}\nアシスタント: "
        used = _count_tokens(llm, cur)
        budget = max(0, n_ctx - max_gen_tokens - 8)
        selected: list[str] = []
        for turn in reversed(eff_history):
            seg = (
                f"ユーザー:\n{turn.user}\nアシスタント:\n{turn.assistant.lstrip()}</s>"
                if nl_tpl
                else f"ユーザー: {turn.user}\nアシスタント: {turn.assistant.lstrip()}</s>"
            )
            seg_len = _count_tokens(llm, seg)
            if used + seg_len > budget:
                break
            selected.append(seg)
            used += seg_len
        selected.reverse()
        prompt = "".join(selected) + cur
    else:
        prompt = message

    prompt_tokens = _count_tokens(llm, prompt)
    if prompt_tokens >= n_ctx - 16:
        raise ValueError(f"入力がコンテキスト上限（{n_ctx}トークン）を超えています。短くしてください。")
    eff_max_tokens = min(max_gen_tokens, n_ctx - prompt_tokens - 2)
    return prompt, prompt_tokens, eff_max_tokens


class Turn(BaseModel):
    user: str = Field(..., max_length=1200)
    assistant: str = Field(..., max_length=2400)


class ChatRequest(BaseModel):
    mode: Literal["instruct", "base"] = "instruct"
    model: str | None = Field(default=None, max_length=64)
    message: str = Field(..., min_length=1, max_length=1200)
    history: list[Turn] = Field(default_factory=list)
    use_tools: bool = True
    temperature: float = Field(default=0.35, ge=0.0, le=1.2)
    max_tokens: int = Field(default=400, ge=16, le=320)
    detail_mode: Literal["auto", "short", "long"] = "auto"
    turnstile_token: str | None = Field(default=None, max_length=4096)


@app.get("/")
def index():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/api/status")
def api_status(request: Request):
    ip = get_client_ip(request)
    verified = (not TURNSTILE_ENABLED) or _verify_session(request.cookies.get(_SESSION_COOKIE))
    instruct_models = [
        {
            "id": k,
            "label": v["label"],
            "item_label": v.get("item_label", v["label"]),
            "group": v.get("group", ""),
            "group_note": v.get("group_note", ""),
            "n_ctx": v["n_ctx"],
            "cost_weight": float(v.get("cost_weight", 1.0)),
            "disabled": bool(v.get("disabled")),
            "note": v.get("note", ""),
        }
        for k, v in INSTRUCT_MODELS.items()
        if v.get("disabled") or os.path.exists(v["path"])
    ]
    return {
        "model_instruct": "rsu/Dense_750M_ja_2k_instruct_v3 (FP16 無量子化)",
        "model_base": "rsu/Dense_750M_ja (FP16 無量子化)",
        "instruct_models": instruct_models,
        "default_model": DEFAULT_INSTRUCT_MODEL,
        "rate_limit_per_min": RATE_LIMIT_PER_MIN,
        "rate_limit_tokens_per_day": RATE_LIMIT_TOKENS_PER_DAY,
        "remaining_tokens_today": limiter.get_remaining(ip),
        "max_turns": MAX_TURNS,
        "turnstile_enabled": TURNSTILE_ENABLED,
        "turnstile_site_key": TURNSTILE_SITE_KEY if TURNSTILE_ENABLED else "",
        "turnstile_verified": verified,
        "available_modes": {
            "instruct": os.path.exists(INSTRUCT_GGUF),
            "base": os.path.exists(BASE_GGUF),
        },
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


_STREAM_END = object()


def _next_chunk(it):
    return next(it, _STREAM_END)


@app.post("/api/chat")
async def api_chat(req: ChatRequest, request: Request):
    ip = get_client_ip(request)
    need_set_cookie = False
    if TURNSTILE_ENABLED and not _verify_session(request.cookies.get(_SESSION_COOKIE)):
        if not req.turnstile_token:
            raise HTTPException(status_code=403, detail="送信前に人間確認を完了してください。")
        if not _verify_turnstile(req.turnstile_token, ip):
            raise HTTPException(status_code=403, detail="人間確認に失敗しました。もう一度お試しください。")
        need_set_cookie = True

    ok, err_msg, remaining = limiter.check_start(ip)
    if not ok:
        raise HTTPException(status_code=429, detail=err_msg)

    async def generate():
        t0 = time.perf_counter()

        # Instruct モードかつツール補助 ON
        if req.mode == "instruct" and req.use_tools:
            calc_ans = try_math_assist(req.message)
            if calc_ans is not None:
                yield _sse("token", {"text": calc_ans})
                yield _sse("done", {
                    "source": "calc",
                    "tokens": 0,
                    "elapsed": round(time.perf_counter() - t0, 4),
                    "tok_s": 0.0,
                    "remaining_tokens_today": limiter.get_remaining(ip),
                })
                return
            dt_ans = try_datetime_assist(req.message)
            if dt_ans is not None:
                yield _sse("token", {"text": dt_ans})
                yield _sse("done", {
                    "source": "clock",
                    "tokens": 0,
                    "elapsed": round(time.perf_counter() - t0, 4),
                    "tok_s": 0.0,
                    "remaining_tokens_today": limiter.get_remaining(ip),
                })
                return

        # 推論パラメータ (cfg_09 ベース: ループ抑制重視)
        if req.mode == "instruct":
            stop = ["</s>", "ユーザー:", "アシスタント:", "\nユーザー", "\nアシスタント"]
            rep_pen = 1.15
            top_k, top_p, min_p = 30, 0.85, 0.05
        else:
            stop = ["</s>"]
            rep_pen = 1.12
            top_k, top_p, min_p = 30, 0.85, 0.05

        n_tok = 0
        prompt_tokens = 0
        eff_min = 0
        model_ctx = N_CTX
        cost_weight = 1.0
        remaining_after = limiter.get_remaining(ip)
        try:
            if manager.async_lock.locked():
                yield _sse("status", {"text": "順番待ちしています..."})
            async with manager.async_lock:
                rem_before = limiter.get_remaining(ip)
                if rem_before <= 0:
                    yield _sse("error", {"message": f"本日のトークン上限（{RATE_LIMIT_TOKENS_PER_DAY:,} tok）に達しました。明日またお試しください。"})
                    return
                if req.mode == "instruct":
                    _, mcfg = manager.resolve_instruct(req.model)
                    model_ctx, nl_tpl = mcfg["n_ctx"], mcfg["nl_tpl"]
                    cost_weight = float(mcfg.get("cost_weight", 1.0))
                else:
                    model_ctx, nl_tpl = N_CTX, False
                    cost_weight = 3.5
                max_by_quota = max(1, int(rem_before / cost_weight))
                if not manager.is_loaded(req.mode, req.model):
                    yield _sse("status", {"text": "モデルを読み込んでいます..."})
                llm = await anyio.to_thread.run_sync(manager.get_model, req.mode, req.model)
                target_max, target_min = (
                    _resolve_length_policy(req.message, req.detail_mode, req.max_tokens)
                    if req.mode == "instruct"
                    else (req.max_tokens, 0)
                )
                target_max = min(target_max, max_by_quota)
                prompt, prompt_tokens, eff_max_tokens = await anyio.to_thread.run_sync(
                    _build_prompt, llm, req.mode, req.message, req.history, target_max, model_ctx, nl_tpl
                )
                eff_min = min(target_min, max(0, eff_max_tokens - 16))
                eos_id = llm.token_eos()
                bad_ids = manager.bad_ids
                attempt_max = min(eff_max_tokens, max(1, model_ctx - prompt_tokens - 2), max_by_quota)
                procs = []
                if bad_ids is not None and len(bad_ids) > 0:
                    def _ban_garbage(input_ids, scores, b=bad_ids):
                        scores[b] = -1e9
                        return scores
                    procs.append(_ban_garbage)
                if eff_min > 0:
                    def _min_tok_proc(input_ids, scores, plen=prompt_tokens, m=eff_min):
                        if len(input_ids) - plen < m:
                            scores[eos_id] = -1e9
                        return scores
                    procs.append(_min_tok_proc)
                lp = LogitsProcessorList(procs) if procs else None

                yield _sse("status", {"text": "考えています..."})
                stream = await anyio.to_thread.run_sync(
                    lambda: llm(
                        prompt,
                        max_tokens=attempt_max,
                        temperature=req.temperature,
                        top_k=top_k,
                        top_p=top_p,
                        min_p=min_p,
                        repeat_penalty=rep_pen,
                        logits_processor=lp,
                        stop=stop,
                        stream=True,
                    )
                )
                try:
                    while True:
                        if await request.is_disconnected():
                            break
                        chunk = await anyio.to_thread.run_sync(_next_chunk, stream)
                        if chunk is _STREAM_END:
                            break
                        delta = chunk["choices"][0].get("text", "")
                        if delta:
                            n_tok += 1
                            yield _sse("token", {"text": delta})
                finally:
                    if hasattr(stream, "close"):
                        stream.close()
        except Exception as e:
            yield _sse("error", {"message": f"推論エラー: {e}"})
            return
        finally:
            if n_tok > 0:
                charged = max(1, round(n_tok * cost_weight))
                remaining_after = limiter.consume_tokens(ip, charged)

        dt = max(time.perf_counter() - t0, 1e-4)
        yield _sse("done", {
            "source": req.mode,
            "length_mode": ("long" if eff_min > 0 else "short") if req.mode == "instruct" else "base",
            "tokens": n_tok,
            "prompt_tokens": prompt_tokens,
            "n_ctx": model_ctx,
            "elapsed": round(dt, 2),
            "tok_s": round(n_tok / dt, 1),
            "remaining_tokens_today": remaining_after,
        })

    resp = StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    if need_set_cookie:
        exp = int(time.time()) + TURNSTILE_TTL_SECONDS
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        resp.set_cookie(
            key=_SESSION_COOKIE,
            value=_sign_session(exp),
            max_age=TURNSTILE_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=is_https,
        )
    return resp
