"""
client/data.py — 合成データ生成・損失計算・勾配計算

クライアント端末内でのみ使用するモジュール。
ここで生成・保持する X, y は raw データ扱いであり、
サーバーには一切送信しない。
"""

from __future__ import annotations

import numpy as np


def generate_data(
    d: int,
    n_samples: int,
    w_true: np.ndarray,
    mu_client: float = 0.0,
    noise_std: float = 0.1,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    合成データ（線形回帰用）を生成する。

    各クライアントが起動時に呼び出し、ローカルに保持する。
    mu_client をクライアントごとに変えることで非IID（データ分布の偏り）を再現する。

    Args:
        d:          特徴量の次元数
        n_samples:  サンプル数
        w_true:     全クライアント共通の真の重みベクトル
        mu_client:  特徴量分布の平均（クライアントごとにずらして非IID感を出す）
        noise_std:  観測ノイズの標準偏差
        seed:       再現性のための乱数シード

    Returns:
        (X, y) のタプル — X: (n_samples, d), y: (n_samples,)
    """
    rng = np.random.default_rng(seed)
    # 特徴量: N(mu_client, 1) から生成（クライアントごとに分布が異なる）
    X = rng.normal(loc=mu_client, scale=1.0, size=(n_samples, d))
    # 目的変数: y = Xw_true + ノイズ
    y = X @ w_true + rng.normal(scale=noise_std, size=n_samples)
    return X, y


def compute_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """
    MSE（平均二乗誤差）損失を計算する。

    loss(w) = (1/n) * Σ (x_j^T w - y_j)^2

    クライアントはこの値を local_loss としてサーバーに報告する。
    ※ 更新前の w_global に対して計算する。
    """
    residual = X @ w - y          # 予測値と真値の残差
    return float(np.mean(residual**2))


def compute_gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    MSE の勾配を計算する。

    ∇loss(w) = (2/n) * X^T (Xw - y)

    クライアントはこの勾配を使って 1-step SGD を実行し、
    delta_w = -lr * ∇loss(w) をサーバーに送る。
    """
    n = X.shape[0]
    residual = X @ w - y          # 予測値と真値の残差
    return (2.0 / n) * (X.T @ residual)
