# Dense 750M / 250M ja Web Chat (Cloud Run 対応)

日本語 2k コンテキストモデル（**750M** / 蒸留版 **250M**）を FastAPI + `llama-cpp-python` で配信する公開用 Web チャットアプリです。

- **アプリ**: https://chat.suba.pro
- **モデル**: https://huggingface.co/rsu/Dense_750M_ja_instruct

## 主な特徴
- **6 モデル切替（ヘッダー左のすりガラス調セレクタ）**
  - **750M（詳しく / 強力）**: `High` (FP16) / `Medium` (INT8, 既定) / `Low` (INT4)
  - **250M（高速）**: `High` (FP16) / `Medium` (INT8) / `Low` (INT4)
  - 1 モデル常駐＋オンデマンド切替設計。起動直後に `lifespan` で既定モデルをバックグラウンド先読み
- **ツール補助・推論ハーネス（`app.py`）**
  - 安全な AST 電卓 + JST 現在日時ツール補助（クオータ非消費）
  - 謎文字マスク（`\t`, `\n`, `\r` 除外）、生成長ポリシー、類似プロンプト連続時の直近履歴スキップ、軽量話題補完
  - `async_lock` + 切断検知による生成途中停止の安全なロック解放
- **公開向け防御**
  - IP ベース（`CF-Connecting-IP` / `X-Forwarded-For` 対応）の日次トークン上限（既定 `20,000 tok/日`）＋モデル別消費倍率（`cost_weight`）
  - 全体混雑度に応じた動的 RPM 制限（通常 `20回/分` → 混雑時 `10回/分` → `2回/分`）
  - Cloudflare Turnstile（初回送信時のみ検証＋`HMAC-SHA256` 署名付き `HttpOnly` Cookie で 2 回目以降スキップ）
- **UI（`static/index.html`）**
  - SSE ストリーミング、発言編集・再生成、Markdown 自動整形、ライト/ダーク対応すりガラス UI、スマホ最適化、履歴非保存の明記

## ディレクトリ構成
- `app.py` — FastAPI バックエンド・推論・ハーネス・レート制限・Turnstile
- `static/index.html` — フロントエンド（単一ファイル）
- `Dockerfile` / `.dockerignore` — Cloud Run デプロイ用（ビルド済み CPU wheel 利用）
- `models/` — GGUF モデル配置先（`.gitignore` 対象）
- `scripts/` — サンプリング評価・LaaJ 用スクリプト（`eval_sampling.py`, `judge_mlx.py`, `laaj.py`）

## 1. ローカル起動

`models/` に必要な `.gguf` ファイルを配置したうえで実行します。

```bash
uv sync
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

ブラウザで `http://127.0.0.1:8000` を開きます。

## 2. GCP Cloud Run へデプロイ

```bash
gcloud run deploy <SERVICE_NAME> \
  --source . \
  --region asia-northeast1 \
  --allow-unauthenticated \
  --cpu 4 \
  --memory 4Gi \
  --concurrency 8 \
  --min-instances 0 \
  --max-instances 1 \
  --set-env-vars TURNSTILE_SITE_KEY=<SITE_KEY>,TURNSTILE_SECRET_KEY=<SECRET_KEY>
```

- `--min-instances 0` により無アクセス時はスケールゼロ（課金ゼロ）になります。
- `LLAMA_CTX=2048` / `LLAMA_THREADS=4` / `RATE_LIMIT_PER_MINUTE=20` / `RATE_LIMIT_TOKENS_PER_DAY=20000` は `Dockerfile` に既定値が入っています。
- 2 回目以降のデプロイでは `--set-env-vars` を省略すれば既存環境変数が引き継がれます。

## 3. Cloudflare Turnstile（任意）

環境変数 `TURNSTILE_SITE_KEY` / `TURNSTILE_SECRET_KEY` を設定すると有効になります（未設定時は無効）。

- `TURNSTILE_TTL_SECONDS`: 認証済み Cookie の有効秒数（既定 `86400` = 24 時間）
- `SESSION_SECRET`: Cookie 署名鍵（省略時は `TURNSTILE_SECRET_KEY` から自動導出）
