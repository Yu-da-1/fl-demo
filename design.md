## コンセプトとスコープ

### 目的
本デモは「データを中央に集めずに、端末内で学習し、統計量だけで全体モデルを更新できる」ことを示す。

### 要件（守ること）
- **Raw禁止**:
  - 端末（Client）にのみ `raw`（特徴量生成前のイベント/ログ相当、および生成後の `X, y` も含む）が存在する
  - サーバー（Aggregator）は `raw` を受け取らない
- **端末内学習**:
  - 各 Client が `w_global` を受け取り、ローカルデータで 1 step（または小さな epoch）学習して `delta_w` を生成する
- **統計量のみ返却**:
  - Client → Server の送信は `delta_w`, `n_samples`, `local_loss`, `receipt` に限定する（`raw` を含まない）
- **全体モデル更新（FedAvg風）**:
  - Server は `delta_w` を `n_samples` で重み付け平均し、`w_global` を更新する
  - これによりラウンドが進行し、全体モデルが改善していくこと（例：loss 低下）を示す
- **報酬（会計）レイヤの最小導入**:
  - Server は update を受理した時点で台帳に即時加算し、`/payout` で参加実績に応じた金額を表示できる（送金自体はしない）

### 期待するデモ出力
- **metrics**: ラウンドごとの `weighted_loss` が概ね低下（必ず単調とは限らない）
- **payout**: 各 client の `rounds_participated` と `amount` がラウンドに応じて増える
- **logs**: round が N 台揃うたびに進む（同期の挙動が追える）
  - 補足：データマーケットというよりは「参加実績（台帳）つきのFL進行」の観測が主目的

### ストーリー
「`raw` を中央に送らず、端末内の学習更新（`delta`）と最小メトリクスだけで、全体モデルを改善できる。さらに update 提出を“参加”として台帳化し、報酬計算（表示）まで一体で扱える。」

## アーキテクチャとデータフロー

### コンポーネント構成
- **Client（端末） × N（固定：例 3）**
  - `raw`（合成）を保持
  - `w_global` を取得し、ローカル学習で `delta_w` と `local_loss` を生成
  - サーバーへ送るのは統計量のみ（`raw` は送らない）
- **Aggregator Server**
  - `w_global` と `round` を保持
  - N 台分の update が揃うと集約（FedAvg 風）して `w_global` 更新、`round++`
  - `metrics_history`（loss）と `payout_ledger`（報酬）を更新

### シーケンス図（例）

```mermaid
sequenceDiagram
  participant S as Aggregator Server
  participant C1 as Client-1
  participant C2 as Client-2
  participant C3 as Client-3

  Note over S: state: w, round=t, pending={}
  Note over C1,C3: state: local raw (X,y)

  C1->>S: GET /job
  S-->>C1: JobSpec (d, lr, N_required, ...)

  par each round (t)
    C1->>S: GET /model?job_id=job-001
    S-->>C1: ModelState {round=t, w}
    Note over C1: local_loss = loss(w, X1,y1)\ntrain 1-step -> delta_w1
    C1->>S: POST /update (round=t, delta_w1, n1, loss1, receipt1)
    S-->>C1: accepted=true (received=k)

    C2->>S: GET /model?job_id=job-001
    S-->>C2: ModelState {round=t, w}
    Note over C2: local_loss, delta_w2
    C2->>S: POST /update (round=t, delta_w2, n2, loss2, receipt2)
    S-->>C2: accepted=true (received=k)

    C3->>S: GET /model?job_id=job-001
    S-->>C3: ModelState {round=t, w}
    Note over C3: local_loss, delta_w3
    C3->>S: POST /update (round=t, delta_w3, n3, loss3, receipt3)
    S-->>C3: accepted=true (received=3)
  end

  Note over S: when received==N_required:\nFedAvg aggregate delta_w\nweighted_loss update\nround=t+1\npending cleared

  S-->>C1: (next GET /model returns round=t+1)
```

## API設計

### エンドポイント一覧
- `GET /job`
- `GET /model?job_id=...`
- `POST /update`
- `GET /metrics?job_id=...`
- `GET /payout?job_id=...`

### データ型

#### JobSpec（response）
- `job_id`: string
- `d`: int（モデル次元）
- `rounds_max`: int
- `lr`: float
- `n_required`: int（固定 N）
- `reward_per_round`: int

#### ModelState（response）
- `job_id`: string
- `round`: int
- `w`: number[]（len=`d`）

#### Receipt（request）
- `receipt_id`: string（uuid 推奨）
- `payload_hash`: string（hex sha256。v0 は形式チェックのみでも可）

#### UpdateRequest（request）
- `job_id`: string
- `round`: int
- `client_id`: string
- `delta_w`: number[]（len=`d`）
- `n_samples`: int
- `local_loss`: float（`w_global` に対する loss）
- `receipt`: Receipt

#### UpdateResponse（response）
- `accepted`: bool
- `reason`: string | null
- `current_round`: int（この update が対象の round。通常 `request.round` と同じ）
- `received`: int（`current_round` に対して受理済み件数。集約前カウント）
- `required`: int（=`n_required`）
- `aggregated`: bool（この update 受理により集約が走ったか）
- `next_round`: int（処理後にサーバーが次に受け付ける round。`aggregated` なら `current_round + 1`、そうでなければ `current_round`）
- `amount`: int | null（accepted 時のみ。client の累積報酬額）

#### MetricsResponse（response）
- `job_id`: string
- `current_round`: int
- `history`: { round:int, weighted_loss:float, total_samples:int }[]

#### PayoutResponse（response）
- `job_id`: string
- `payouts`: { client_id:string, rounds_participated:int, amount:int }[]

### 各API仕様

#### `GET /job`
- **目的**: Client が計算仕様を取得する（v0 は固定 1 ジョブ）
- **Request**: なし
- **Response（200）**: JobSpec

#### `GET /model?job_id=job-001`
- **目的**: Client が現在の `w_global` と `round` を取得
- **Request**
  - query: `job_id`
- **Response（200）**: ModelState

#### `POST /update`
- **目的**: Client が統計量（`delta_w`, `n_samples`, `local_loss`）を提出
- **Request body**: UpdateRequest
- **正常系（200）**: UpdateResponse（`accepted=true`）
- **典型 reject**: 409 / 400 / 422
  - UpdateResponse（`accepted=false`, `reason=...`）

##### Reject 条件と `reason`（固定）
- `400 INVALID_JOB`: `job_id` 不一致
- `409 ROUND_MISMATCH`: `request.round != server.round`
- `409 DUPLICATE_UPDATE`: 同一 `(client_id, round)` が既に受理済み
- `422 BAD_DIM`: `len(delta_w) != d`
- `422 BAD_DELTA`: `delta_w` に NaN/inf が含まれる
- `422 BAD_SAMPLES`: `n_samples <= 0`
- `422 BAD_LOSS`: `local_loss` が NaN/inf/負
- `422 BAD_HASH`: `payload_hash` 形式不正（hex でない / 長さ違い）

##### 受理後のサーバー処理（概要）
1. **重複排除キー登録**: `(client_id, round)` を `seen` に追加
2. **pending に格納**
3. **payout 即時加算**（client_id ごと）
4. **pending 件数が N に達したら**: 集約 → metrics 更新 → `round++`

##### Response フィールドの意味
- `current_round`: この update が対象の round（通常 `request.round` と同じ）
- `received`: `current_round` に対する集約前の受理数（1..N）
- `aggregated`: この POST により集約が実行されたか（= `received` が `required` に到達したか）
- `next_round`: 処理後にサーバーが次に受け付ける round（`aggregated` で t+1、そうでなければ t）
- `amount`: 累積報酬（送金ではない）

#### `GET /metrics?job_id=job-001`
- **目的**: 学習が改善しているか（loss 推移）を観測
- **Request**
  - query: `job_id`
- **Response（200）**: MetricsResponse

#### `GET /payout?job_id=job-001`
- **目的**: 報酬（会計）の確認
- **Request**
  - query: `job_id`
- **Response（200）**: PayoutResponse

## 内部実装詳細（v0推奨）

### v0の方針
- **モデル**: 線形回帰（MSE）を推奨（分類モデル等より簡潔でデモに向く）
- **Client更新**: `w_global` を起点に **1-step SGD** を実行し、`delta_w = w_local - w_global` を送る
- **Server集約**: 受理した `delta_w` を `n_samples` で重み付け平均して `w_global` に加算する
- **Raw禁止（運用面）**:
  - Serverは `delta_w` を含む受信payloadを丸ごとログに出さない（raw相当の漏洩回避）
  - Clientも `X, y` や特徴量統計などをログ出力しない（lossなど最小のみ）

### 数式（線形回帰 + 1-step SGD）
Clientのローカルデータを \(X \in \mathbb{R}^{n \times d}\), \(y \in \mathbb{R}^{n}\)、グローバル重みを \(w \in \mathbb{R}^{d}\) とする。

- **損失（MSE）**:
  \[
  \mathrm{loss}(w) = \frac{1}{n}\sum_{j=1}^{n} (x_j^\top w - y_j)^2
  \]
- **勾配**:
  \[
  \nabla \mathrm{loss}(w) = \frac{2}{n} X^\top (Xw - y)
  \]
- **1-step更新**:
  \[
  w_{\text{local}} = w_{\text{global}} - lr \cdot \nabla \mathrm{loss}(w_{\text{global}})
  \]
- **送信する差分**:
  \[
  \Delta w = w_{\text{local}} - w_{\text{global}} = - lr \cdot \nabla \mathrm{loss}(w_{\text{global}})
  \]

`local_loss` は **更新前**の `w_global` に対する損失として計算する（API定義と整合）。

### Server（Aggregator）の状態（メモリ保持・単一ジョブ v0）
v0では `job_id="job-001"` の単一ジョブを想定し、永続化はしない（プロセス再起動でリセット）。

- `job: JobSpec`
- `round: int`（初期 0）
- `w_global: number[d]`（初期 0 ベクトルまたは小乱数）
- `pending: map[string, PendingUpdate]`（**現行 round のみ保持**。キーは `client_id`）
  - `pending[client_id] = {delta_w, n_samples, local_loss, receipt_id, payload_hash}`
- `seen: set[(client_id, round)]`（重複排除）
- `metrics_history: list[{round, weighted_loss, total_samples}]`
- `payout_ledger: map[string, {rounds_participated, amount}]`
- **並行性ガード**: `POST /update` は状態更新が複数箇所に跨るため、同時実行で二重集約等が起きないよう **単一クリティカルセクション**で保護する（ロック or 単一スレッド運用）。

補足:
- `payout_ledger` に存在しない `client_id` を初めて受理する場合は、`{rounds_participated:0, amount:0}` で初期化してから加算する。

### `POST /update` 内部処理（厳密手順）
`POST /update` は以下を**この順序で**行う（拒否理由の一貫性を保つため）。

1. **クリティカルセクション開始**（以降、状態の読み書きは一括で保護）
2. **Job検証**: `job_id` 不一致 → `400 INVALID_JOB`
3. **Round検証**: `request.round != server.round` → `409 ROUND_MISMATCH`
4. **重複検証**: `(client_id, round)` が `seen` に存在 → `409 DUPLICATE_UPDATE`
5. **入力検証**:
   - `len(delta_w) != d` → `422 BAD_DIM`
   - `delta_w` に NaN/inf → `422 BAD_DELTA`
   - `n_samples <= 0` → `422 BAD_SAMPLES`
   - `local_loss` が NaN/inf/負 → `422 BAD_LOSS`
   - `payload_hash` が不正（hex以外/長さ違い）→ `422 BAD_HASH`
6. **受理処理**:
   - `seen` へ `(client_id, round)` を追加
   - `pending[client_id]` に格納
7. **台帳（報酬）を即時加算**:
   - `payout_ledger[client_id].rounds_participated += 1`
   - `payout_ledger[client_id].amount += reward_per_round`
8. **集約条件チェック**:
   - `received = len(pending)`
   - `aggregated = (received == n_required)`
9. **集約（`aggregated=true` の場合のみ）**:
   - `total = sum_i n_samples_i`
   - `delta_bar = (sum_i n_i * delta_i) / total`
   - `w_global = w_global + delta_bar`
   - `weighted_loss = (sum_i n_i * local_loss_i) / total`
   - `metrics_history.append({round, weighted_loss, total_samples=total})`
   - `pending` をクリア（次roundへ持ち越さない）
   - `round += 1`
10. **レスポンス構築**:
   - `current_round = request.round`
   - `required = n_required`
   - `next_round = server.round`（集約したなら `current_round + 1` と一致）
   - `amount = payout_ledger[client_id].amount`
11. **クリティカルセクション終了**

補足:
- Serverが返す `current_round` は「このupdateが属するround」で、`next_round` は「処理後にサーバが受け付けるround」。
- `metrics_history` の `weighted_loss` は「各clientが報告した `local_loss` の加重平均」であり、サーバー側のグローバル評価ではない（v0ではこれで十分）。
- **拒否時のレスポンス形**: HTTPステータスは `400/409/422` を返しつつ、ボディは `UpdateResponse` 形式で `accepted=false`, `reason=<固定文字列>`, `amount=null` とする（クライアント側実装を単純化）。

### Receipt / payload_hash（v0の扱い）
- v0は **形式チェックのみ**でよい（`payload_hash` が「hex文字列」「長さ64」であること）。
- 将来の拡張余地として、`payload_hash` の推奨定義例:
  - `job_id, round, client_id, delta_w, n_samples, local_loss` をキー順固定のJSONにし、浮動小数は丸め（例: 小数8桁）で正規化して sha256。

### Client（端末）の内部実装（rawは端末内のみ）

#### ローカルデータ（合成）の生成
- 各clientは起動時にローカルで `X, y` を生成して保持する（この `X, y` も raw 扱いで外に出さない）。
- **非IID感**を出したい場合、clientごとに特徴量分布の平均を少しずらす（例: `X ~ N(mu_client, 1)`）。
- 真の重み `w_true` は全client共通とし、`y = X @ w_true + noise`（デモで収束が見えやすい）。

#### ローカル更新の手順（毎round）
1. `GET /model` で `{round, w}` を取得（`w` が `w_global`）
2. `w` に対する `local_loss` を計算（更新前）
3. 1-step SGDで `delta_w` を生成（上記の式）
4. `POST /update` で `{delta_w, n_samples, local_loss, receipt}` を送信

#### 典型エラー時のクライアント挙動（推奨）
- `409 ROUND_MISMATCH`: 直ちに `GET /model` し直して、そのroundで再計算（またはその更新を捨てて次へ）
- `409 DUPLICATE_UPDATE`: 基本起きない想定だが、起きたら次の `GET /model` へ進む

### ログ方針（raw漏洩を避ける）
- Serverログ:
  - 記録してよい: `round`, `client_id`, `accepted/reason`, `received/required`, `aggregated`, `weighted_loss(集約時のみ)`
  - **記録しない**: `delta_w` の中身、受信JSON全文
- Clientログ:
  - 記録してよい: `round`, `local_loss`, `accepted`, `amount`
  - **記録しない**: `X, y`、特徴量統計、サンプルの具体値

### 推奨ファイル構成（Claude Codeに渡しやすい最小）
- `server/app.py`（HTTPエンドポイント）
- `server/schemas.py`（リクエスト/レスポンス型）
- `server/state.py`（状態、バリデーション、集約、台帳、メトリクス）
- `client/client.py`（1クライアントの実行ループ）
- `client/data.py`（合成データ生成、loss/grad）
- `client/run_clients.py`（Nクライアント並行実行）

### `GET /metrics` / `GET /payout` の内部仕様（v0）
- `GET /metrics`
  - `current_round`: サーバーが現在受け付けている round（= `server.round`）
  - `history`: 集約が走った round のみが入り、要素数は最大 `rounds_max`（集約ごとに1件増える）
- `GET /payout`
  - `payouts`: `payout_ledger` の全エントリを返す（デモの見やすさのため `client_id` 昇順ソート推奨）