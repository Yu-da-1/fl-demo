"""
client/run_clients.py — N クライアント並行実行スクリプト

3台のクライアントを asyncio で並行起動し、FL の全ラウンドを実行する。
全ラウンド終了後、サーバーから metrics（loss 推移）と payout（報酬台帳）を
取得して結果を表示する。

使い方:
  1. サーバーを起動:  python -m server.app
  2. クライアント実行: python -m client.run_clients
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import numpy as np

from .client import run_client
from .data import generate_data

logger = logging.getLogger(__name__)

# 接続先サーバーの URL
BASE_URL = "http://127.0.0.1:8000"
# クライアント台数（サーバーの n_required と合わせる）
N_CLIENTS = 3
# 各クライアントが保持するサンプル数
N_SAMPLES_PER_CLIENT = 200
# 合成データのノイズ標準偏差
NOISE_STD = 0.1


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # --- ジョブ仕様の取得 ---
    # サーバーから次元数 d を取得して、データ生成に使う
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=10) as http:
        resp = await http.get("/job")
        resp.raise_for_status()
        job = resp.json()

    d: int = job["d"]

    # --- 真の重みベクトル生成 ---
    # 全クライアント共通の w_true を生成（デモで収束が見えやすくするため）
    rng = np.random.default_rng(42)
    w_true = rng.normal(size=d)
    logger.info("w_true = %s", w_true.tolist())

    # --- クライアントごとの合成データ生成 ---
    # mu_client を -1, 0, 1 とずらして非IID感を再現
    # ※ X, y は各クライアント内に留まり、サーバーには送らない（raw 扱い）
    clients: list[tuple[str, np.ndarray, np.ndarray]] = []
    for i in range(N_CLIENTS):
        client_id = f"client-{i + 1:03d}"
        mu_client = float(i) - 1.0  # クライアント1: -1, 2: 0, 3: 1
        X, y = generate_data(
            d=d,
            n_samples=N_SAMPLES_PER_CLIENT,
            w_true=w_true,
            mu_client=mu_client,
            noise_std=NOISE_STD,
            seed=100 + i,
        )
        clients.append((client_id, X, y))

    # --- 全クライアントを並行実行 ---
    # asyncio.create_task で各クライアントを非同期タスクとして起動し、
    # gather で全員の完了を待つ
    tasks = [
        asyncio.create_task(run_client(BASE_URL, cid, X, y))
        for cid, X, y in clients
    ]
    await asyncio.gather(*tasks)

    # --- 結果表示 ---
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=10) as http:
        # Metrics: ラウンドごとの weighted_loss が低下していることを確認
        resp = await http.get("/metrics", params={"job_id": job["job_id"]})
        metrics = resp.json()
        print("\n===== Metrics =====")
        for entry in metrics["history"]:
            print(f"  round={entry['round']}  weighted_loss={entry['weighted_loss']:.6f}  samples={entry['total_samples']}")

        # Payout: 各クライアントの参加ラウンド数と累積報酬を確認
        resp = await http.get("/payout", params={"job_id": job["job_id"]})
        payout = resp.json()
        print("\n===== Payout =====")
        for p in payout["payouts"]:
            print(f"  {p['client_id']}  rounds={p['rounds_participated']}  amount={p['amount']}")


if __name__ == "__main__":
    asyncio.run(main())
