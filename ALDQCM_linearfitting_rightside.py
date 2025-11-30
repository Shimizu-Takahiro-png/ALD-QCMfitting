import numpy as np
import pandas as pd

# ==========================================
# データ読み込み（1列目 x, 2列目 y）
# ==========================================
csv_path = "1128_ALDQCM_forfitting.csv"  # 自分の環境に合わせてパスを書き換えてね
df = pd.read_csv(csv_path, header=None)
x = df[0].values.astype(float)
y = df[1].values.astype(float)


def fit_right_linear_and_metrics(x, y, C):
    """
    x, y : 1次元配列（元データ）
    C    : しきい値（整数）。x >= C のデータだけを直線でフィットする。

    戻り値:
        slope, intercept, rss, tss, r2, n_tail
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # 尾部データ (x >= C) を抽出
    mask = (x >= C)
    x_tail = x[mask]
    y_tail = y[mask]
    n_tail = len(x_tail)

    if n_tail < 2:
        # 2点未満だと直線フィットできないので例外
        raise ValueError("尾部のデータ点数が少なすぎます (n_tail < 2).")

    # 直線回帰 y = a x + b
    X = np.column_stack([x_tail, np.ones_like(x_tail)])  # 列 [x, 1]
    beta, *_ = np.linalg.lstsq(X, y_tail, rcond=None)
    a, b = beta  # 傾きと切片

    # 予測値
    y_hat = X @ beta

    # RSS, TSS, R^2 の計算（尾部だけで）
    rss = np.sum((y_tail - y_hat) ** 2)
    tss = np.sum((y_tail - y_tail.mean()) ** 2)
    r2 = 1.0 - rss / tss if tss > 0 else np.nan

    return a, b, rss, tss, r2, n_tail


if __name__ == "__main__":
    results = []

    # C = 1〜50 を総当たり
    for C in range(1, 51):
        try:
            a, b, rss, tss, r2, n_tail = fit_right_linear_and_metrics(x, y, C)
            results.append((C, a, b, rss, tss, r2, n_tail))
        except ValueError:
            # n_tail < 2 の場合はスキップ
            continue

    # DataFrame にまとめる
    res_df = pd.DataFrame(
        results,
        columns=["C", "slope_a", "intercept_b", "RSS", "TSS", "R2", "n_tail"]
    )

    # 全 C の結果を表示（多いなら head() や to_csv に変えてOK）
    print(res_df)

    # 例: n_tail がある程度多いものの中で R2 最大の C を探す
    min_tail = 5  # 例えば「尾部が5点以上あるCだけ見る」
    valid = res_df[res_df["n_tail"] >= min_tail]
    best_row = valid.loc[valid["R2"].idxmax()]

    print("\n=== Best C (with n_tail >= {0}) ===".format(min_tail))
    print(best_row)
