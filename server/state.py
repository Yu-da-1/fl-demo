"""
server/state.py — サーバーの状態管理・バリデーション・FedAvg 集約ロジック

単一ジョブ (v0) のメモリ上状態を保持し、POST /update の厳密な処理手順
（設計書の11ステップ）をスレッドセーフに実装する。
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field

from .schemas import (
    JobSpec,
    MetricsEntry,
    UpdateRequest,
    UpdateResponse,
)

# payload_hash の形式チェック用: 16進数64文字（SHA-256）
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass
class _PendingUpdate:
    """現行ラウンドで受理済みだがまだ集約されていないクライアントの update 情報。"""
    delta_w: list[float]     # クライアントが送った重み差分
    n_samples: int           # クライアントのサンプル数
    local_loss: float        # クライアントが報告した損失値
    receipt_id: str          # 受領証ID
    payload_hash: str        # ペイロードハッシュ


@dataclass
class _PayoutRecord:
    """クライアントごとの報酬台帳レコード。"""
    rounds_participated: int = 0   # 参加ラウンド数
    amount: int = 0                # 累積報酬額


@dataclass
class ServerState:
    """
    Aggregator サーバーの全状態を保持するクラス。

    - job:              ジョブ仕様（次元数、学習率、クライアント数 etc.）
    - round:            現在のラウンド番号（集約ごとに +1）
    - w_global:         グローバルモデルの重みベクトル（初期値はゼロベクトル）
    - pending:          現行ラウンドで受理した update（client_id → _PendingUpdate）
    - seen:             重複排除用のセット（(client_id, round) のペア）
    - metrics_history:  集約ごとの損失履歴
    - payout_ledger:    クライアントごとの報酬台帳
    - _lock:            並行リクエストから状態を保護するためのロック
    """
    job: JobSpec
    round: int = 0
    w_global: list[float] = field(default_factory=list)
    pending: dict[str, _PendingUpdate] = field(default_factory=dict)
    seen: set[tuple[str, int]] = field(default_factory=set)
    metrics_history: list[MetricsEntry] = field(default_factory=list)
    payout_ledger: dict[str, _PayoutRecord] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        """w_global が未設定の場合、ゼロベクトルで初期化する。"""
        if not self.w_global:
            self.w_global = [0.0] * self.job.d

    # ------------------------------------------------------------------
    # POST /update のメイン処理
    # 設計書の「POST /update 内部処理（厳密手順）」に従い、
    # ステップ 1〜11 をこの順序で実行する。
    # ------------------------------------------------------------------
    def process_update(self, req: UpdateRequest) -> tuple[UpdateResponse, int]:
        """
        クライアントからの update を処理する。

        Returns:
            (UpdateResponse, HTTPステータスコード) のタプル
        """
        # ステップ1: クリティカルセクション開始（ロック取得）
        # 同時実行による二重集約や不整合を防ぐ
        with self._lock:
            # ステップ2: ジョブID 検証
            # リクエストの job_id がサーバーのジョブと一致するか確認
            if req.job_id != self.job.job_id:
                return self._reject(req, 400, "INVALID_JOB")

            # ステップ3: ラウンド番号 検証
            # クライアントが送ったラウンドと現行ラウンドが一致するか確認
            if req.round != self.round:
                return self._reject(req, 409, "ROUND_MISMATCH")

            # ステップ4: 重複 検証
            # 同じクライアントが同じラウンドで既に update を送っていないか確認
            if (req.client_id, req.round) in self.seen:
                return self._reject(req, 409, "DUPLICATE_UPDATE")

            # ステップ5: 入力データ 検証（順序が重要 — 設計書の reject 優先度に従う）
            # 5-a: delta_w の次元数がモデル次元 d と一致するか
            if len(req.delta_w) != self.job.d:
                return self._reject(req, 422, "BAD_DIM")
            # 5-b: delta_w に NaN や inf が含まれていないか
            if any(math.isnan(v) or math.isinf(v) for v in req.delta_w):
                return self._reject(req, 422, "BAD_DELTA")
            # 5-c: サンプル数が正の値か
            if req.n_samples <= 0:
                return self._reject(req, 422, "BAD_SAMPLES")
            # 5-d: local_loss が有効な非負の値か
            if math.isnan(req.local_loss) or math.isinf(req.local_loss) or req.local_loss < 0:
                return self._reject(req, 422, "BAD_LOSS")
            # 5-e: payload_hash が正しい形式（16進数64文字 = SHA-256）か
            if not _HEX64_RE.match(req.receipt.payload_hash):
                return self._reject(req, 422, "BAD_HASH")

            # ステップ6: 受理 — 重複排除キーと pending に登録
            self.seen.add((req.client_id, req.round))
            self.pending[req.client_id] = _PendingUpdate(
                delta_w=req.delta_w,
                n_samples=req.n_samples,
                local_loss=req.local_loss,
                receipt_id=req.receipt.receipt_id,
                payload_hash=req.receipt.payload_hash,
            )

            # ステップ7: 報酬台帳に即時加算
            # 新しいクライアントの場合はレコードを初期化してから加算
            rec = self.payout_ledger.setdefault(req.client_id, _PayoutRecord())
            rec.rounds_participated += 1
            rec.amount += self.job.reward_per_round

            # ステップ8: 集約条件チェック
            # 受理済み件数が n_required に到達したら集約を実行する
            received = len(self.pending)
            aggregated = received == self.job.n_required

            # ステップ9: FedAvg 集約（条件を満たした場合のみ）
            if aggregated:
                self._aggregate()

            # ステップ10: レスポンス構築
            return (
                UpdateResponse(
                    accepted=True,
                    reason=None,
                    current_round=req.round,        # この update が属するラウンド
                    received=received,               # 現ラウンドの受理件数
                    required=self.job.n_required,    # 集約に必要な件数
                    aggregated=aggregated,           # この update で集約が走ったか
                    next_round=self.round,           # 集約後なら +1 されている
                    amount=rec.amount,               # クライアントの累積報酬
                ),
                200,
            )
            # ステップ11: クリティカルセクション終了（with 文で自動解放）

    # ------------------------------------------------------------------
    # FedAvg 集約
    # 全クライアントの delta_w を n_samples で加重平均し、
    # グローバルモデルを更新する。
    # ------------------------------------------------------------------
    def _aggregate(self) -> None:
        """
        FedAvg 風の集約を実行する。

        1. 各クライアントの delta_w を n_samples で加重平均 → delta_bar
        2. w_global += delta_bar でグローバルモデルを更新
        3. local_loss の加重平均を metrics_history に記録
        4. pending をクリアし、ラウンド番号を +1
        """
        d = self.job.d
        # 全クライアントの合計サンプル数を計算
        total_n = sum(p.n_samples for p in self.pending.values())
        delta_bar = [0.0] * d
        weighted_loss = 0.0

        # 各クライアントの寄与をサンプル数で重み付けして加算
        for p in self.pending.values():
            w = p.n_samples / total_n    # このクライアントの重み（サンプル比率）
            weighted_loss += w * p.local_loss
            for i in range(d):
                delta_bar[i] += w * p.delta_w[i]

        # グローバルモデルに加重平均 delta を適用
        for i in range(d):
            self.w_global[i] += delta_bar[i]

        # メトリクス履歴に記録（loss 推移の観測用）
        self.metrics_history.append(
            MetricsEntry(
                round=self.round,
                weighted_loss=weighted_loss,
                total_samples=total_n,
            )
        )

        # 次のラウンドへ — pending をクリアしてラウンド番号を進める
        self.pending.clear()
        self.round += 1

    # ------------------------------------------------------------------
    # 拒否レスポンス生成ヘルパー
    # ------------------------------------------------------------------
    def _reject(self, req: UpdateRequest, status: int, reason: str) -> tuple[UpdateResponse, int]:
        """
        拒否時の UpdateResponse を生成する。

        accepted=False, amount=None とし、拒否理由を reason にセットする。
        HTTPステータスは 400/409/422 のいずれか。
        """
        return (
            UpdateResponse(
                accepted=False,
                reason=reason,
                current_round=req.round,
                received=len(self.pending),
                required=self.job.n_required,
                aggregated=False,
                next_round=self.round,
                amount=None,
            ),
            status,
        )
