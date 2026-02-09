"""
client/client.py — 1クライアントの FL 実行ループ

毎ラウンド以下を繰り返す:
  1. GET /model でグローバルモデル (w_global) を取得
  2. ローカルデータで loss を計算（更新前の評価）
  3. 1-step SGD で delta_w を生成
  4. POST /update で統計量のみ（delta_w, n_samples, local_loss, receipt）を送信

※ raw データ (X, y) はこのモジュール内に留まり、サーバーには送らない
※ ログ出力は round, local_loss, accepted, amount のみ（raw は出さない）
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid

import httpx
import numpy as np

from .data import compute_gradient, compute_loss

logger = logging.getLogger(__name__)


def _make_payload_hash(
    job_id: str,
    round_: int,
    client_id: str,
    delta_w: list[float],
    n_samples: int,
    local_loss: float,
) -> str:
    """
    送信ペイロードの SHA-256 ハッシュを生成する。

    キー順を固定した JSON 文字列を作り、浮動小数は小数8桁に丸めて正規化する。
    サーバー側は v0 では形式チェック（hex 64文字）のみ行う。
    """
    obj = {
        "client_id": client_id,
        "delta_w": [round(v, 8) for v in delta_w],
        "job_id": job_id,
        "local_loss": round(local_loss, 8),
        "n_samples": n_samples,
        "round": round_,
    }
    # sort_keys=True でキー順を固定、separators でスペースを除去して正規化
    canonical = json.dumps(obj, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


async def run_client(
    base_url: str,
    client_id: str,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    """
    1つの FL クライアントを rounds_max まで実行する。

    Args:
        base_url:   Aggregator サーバーの URL
        client_id:  このクライアントの識別子
        X:          ローカルの特徴量データ（raw — 外部に送らない）
        y:          ローカルの目的変数（raw — 外部に送らない）
    """
    async with httpx.AsyncClient(base_url=base_url, timeout=30) as http:
        # --- ジョブ仕様の取得 ---
        # 学習率、次元数、最大ラウンド数などをサーバーから取得
        resp = await http.get("/job")
        resp.raise_for_status()
        job = resp.json()
        job_id: str = job["job_id"]
        lr: float = job["lr"]
        rounds_max: int = job["rounds_max"]
        n_samples = X.shape[0]

        # すでに自分が update を提出済みの round を記録し、
        # 同一 round に対して二重送信（→ DUPLICATE_UPDATE 連打）しないようにする。
        last_submitted_round: int | None = None

        current_round = 0
        while current_round < rounds_max:
            # --- グローバルモデルの取得 ---
            # サーバーから現在の w_global とラウンド番号を取得
            resp = await http.get("/model", params={"job_id": job_id})
            resp.raise_for_status()
            model = resp.json()
            server_round: int = model["round"]

            # サーバーが rounds_max に到達していたら終了
            if server_round >= rounds_max:
                logger.info("[%s] server reached rounds_max, stopping", client_id)
                break

            # すでにこの round の update を提出済みなら、次 round になるまで待つ（POSTしない）
            if last_submitted_round == server_round:
                await asyncio.sleep(0.2)
                continue

            w_global = np.array(model["w"])

            # --- ローカル損失の計算（更新前） ---
            # w_global に対する MSE を計算し、サーバーに報告する値とする
            local_loss = compute_loss(w_global, X, y)

            # --- 1-step SGD によるローカル更新 ---
            # 勾配を計算し、delta_w = -lr * ∇loss(w_global) を求める
            # ※ w_local = w_global + delta_w だが、送るのは差分 delta_w のみ
            grad = compute_gradient(w_global, X, y)
            delta_w = (-lr * grad).tolist()

            # --- 受領証（Receipt）の作成 ---
            # ペイロードのハッシュを添付して改ざん検知に備える
            payload_hash = _make_payload_hash(
                job_id, server_round, client_id, delta_w, n_samples, local_loss,
            )
            receipt = {
                "receipt_id": str(uuid.uuid4()),
                "payload_hash": payload_hash,
            }

            # --- サーバーへ update を送信 ---
            # 送るのは統計量のみ: delta_w, n_samples, local_loss, receipt
            # raw データ (X, y) は一切含まない
            body = {
                "job_id": job_id,
                "round": server_round,
                "client_id": client_id,
                "delta_w": delta_w,
                "n_samples": n_samples,
                "local_loss": local_loss,
                "receipt": receipt,
            }
            resp = await http.post("/update", json=body)
            result = resp.json()

            # --- レスポンスの処理 ---
            if result.get("accepted"):
                # 受理された: ログ出力して次のラウンドへ
                logger.info(
                    "[%s] round=%d  local_loss=%.6f  accepted=True  amount=%s",
                    client_id, server_round, local_loss, result.get("amount"),
                )
                # この round は提出済みにする（同一 round で二重送信しない）
                last_submitted_round = server_round
                # next_round を参照して、集約済みなら次ラウンドに進む
                current_round = result["next_round"]
            else:
                reason = result.get("reason", "")
                if reason == "ROUND_MISMATCH":
                    # ラウンド不一致: GET /model をやり直して再計算する
                    logger.info("[%s] ROUND_MISMATCH, retrying", client_id)
                    await asyncio.sleep(0.1)
                    continue
                elif reason == "DUPLICATE_UPDATE":
                    # 重複: 既に受理済みなので次のラウンドへ進む
                    logger.info("[%s] DUPLICATE_UPDATE, moving on", client_id)
                    last_submitted_round = server_round
                    current_round = result["next_round"]
                else:
                    # その他のエラー（BAD_DIM 等）: 致命的なので停止
                    logger.warning("[%s] rejected: %s", client_id, reason)
                    break
