"""
server/app.py — FastAPI HTTPエンドポイント

Aggregator サーバーの5つのエンドポイントを定義する。
- GET  /job      : ジョブ仕様の取得
- GET  /model    : 現在のグローバルモデル（重み）の取得
- POST /update   : クライアントからの学習結果（統計量のみ）の受付
- GET  /metrics  : 学習進行（loss 推移）の観測
- GET  /payout   : 報酬台帳の確認

※ ログ方針: delta_w の中身や受信 JSON 全文はログに出さない（raw 漏洩防止）
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse

from .schemas import (
    JobSpec,
    MetricsResponse,
    ModelState,
    PayoutEntry,
    PayoutResponse,
    UpdateRequest,
    UpdateResponse,
)
from .state import ServerState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# デフォルトジョブ設定（v0: 単一ジョブ固定）
# d=5 次元の線形回帰モデル、3クライアント、最大10ラウンド
# ---------------------------------------------------------------------------
DEFAULT_JOB = JobSpec(
    job_id="job-001",
    d=5,
    rounds_max=10,
    lr=0.05,
    n_required=3,
    reward_per_round=100,
)

# サーバー状態をメモリ上に保持（プロセス再起動でリセットされる）
state = ServerState(job=DEFAULT_JOB)

app = FastAPI(title="FL Aggregator")


# ---------------------------------------------------------------------------
# GET /job — ジョブ仕様の取得
# クライアントが学習を開始する前に、次元数・学習率・必要クライアント数などを取得する
# ---------------------------------------------------------------------------
@app.get("/job", response_model=JobSpec)
def get_job() -> JobSpec:
    return state.job


# ---------------------------------------------------------------------------
# GET /model — 現在のグローバルモデルの取得
# クライアントは毎ラウンド開始時にこれを呼び、最新の w_global を受け取る
# ---------------------------------------------------------------------------
@app.get("/model", response_model=ModelState)
def get_model(job_id: str = Query(...)) -> ModelState | JSONResponse:
    # job_id の一致を確認
    if job_id != state.job.job_id:
        return JSONResponse(status_code=400, content={"detail": "INVALID_JOB"})
    return ModelState(job_id=state.job.job_id, round=state.round, w=state.w_global)


# ---------------------------------------------------------------------------
# POST /update — クライアントからの学習結果の受付
# 統計量（delta_w, n_samples, local_loss）のみを受け取り、
# raw データ (X, y) は一切受け取らない。
# N台分の update が揃ったら FedAvg 集約を実行する。
# ---------------------------------------------------------------------------
@app.post("/update", response_model=UpdateResponse)
def post_update(req: UpdateRequest) -> UpdateResponse | JSONResponse:
    # state.py の process_update で検証・受理・集約を一括処理
    resp, status = state.process_update(req)

    # ログ出力（delta_w の中身は出さない — raw 漏洩防止）
    if resp.accepted:
        log_msg = (
            f"round={resp.current_round} client={req.client_id} "
            f"accepted received={resp.received}/{resp.required}"
        )
        # 集約が実行された場合は、ラウンド進行と加重平均損失も記録
        if resp.aggregated:
            log_msg += f" AGGREGATED -> round={resp.next_round}"
            last = state.metrics_history[-1] if state.metrics_history else None
            if last:
                log_msg += f" weighted_loss={last.weighted_loss:.6f}"
        logger.info(log_msg)
    else:
        # 拒否時: ラウンド番号・クライアントID・拒否理由のみログ出力
        logger.info(
            "round=%d client=%s rejected=%s",
            req.round, req.client_id, resp.reason,
        )

    # 拒否時は適切な HTTP ステータスコード (400/409/422) で返す
    # ボディは UpdateResponse 形式を維持（クライアント実装の簡素化のため）
    if status != 200:
        return JSONResponse(status_code=status, content=resp.model_dump())
    return resp


# ---------------------------------------------------------------------------
# GET /metrics — 学習進行（loss 推移）の観測
# 集約が実行されたラウンドごとの weighted_loss を返す
# ---------------------------------------------------------------------------
@app.get("/metrics", response_model=MetricsResponse)
def get_metrics(job_id: str = Query(...)) -> MetricsResponse | JSONResponse:
    if job_id != state.job.job_id:
        return JSONResponse(status_code=400, content={"detail": "INVALID_JOB"})
    return MetricsResponse(
        job_id=state.job.job_id,
        current_round=state.round,
        history=state.metrics_history,
    )


# ---------------------------------------------------------------------------
# GET /payout — 報酬台帳の確認
# 各クライアントの参加ラウンド数と累積報酬額を client_id 昇順で返す
# ---------------------------------------------------------------------------
@app.get("/payout", response_model=PayoutResponse)
def get_payout(job_id: str = Query(...)) -> PayoutResponse | JSONResponse:
    if job_id != state.job.job_id:
        return JSONResponse(status_code=400, content={"detail": "INVALID_JOB"})
    # 台帳の全エントリを PayoutEntry に変換し、client_id 昇順でソート
    payouts = sorted(
        (
            PayoutEntry(
                client_id=cid,
                rounds_participated=rec.rounds_participated,
                amount=rec.amount,
            )
            for cid, rec in state.payout_ledger.items()
        ),
        key=lambda p: p.client_id,
    )
    return PayoutResponse(job_id=state.job.job_id, payouts=payouts)


# ---------------------------------------------------------------------------
# 直接実行時のエントリポイント
# python -m server.app で起動するとポート 8000 でサーバーが立つ
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(app, host="0.0.0.0", port=8000)
