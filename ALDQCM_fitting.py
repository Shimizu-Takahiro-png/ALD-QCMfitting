import numpy as np
import pandas as pd

# ==========================================
# データ読み込み（1列目 x=1..50, 2列目 y）
# ==========================================
df = pd.read_csv("1128_ALDQCM_forfitting.csv", header=None)
x = df[0].values.astype(float)
y = df[1].values.astype(float)
n_data = len(x)


def fit_poly_plus_linear_value_continuous(x, y, deg, c_min=1, c_max=50):
    """
    左: deg 次多項式, 右: 1次関数
    条件: x=C で「値のみ連続」（傾きは不連続でOK）
    C を整数 c_min〜c_max で総当たりして、
    AIC が最小になる C とパラメータを返す。

    モデル:
      x <= C:  y = p_deg x^deg + ... + p1 x + p0
      x >  C:  y = P(C) + s (x - C)
              (P(C) = 左多項式の C での値)

    パラメータ:
      p_deg, ..., p0, s  （合計 deg+2 個）
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)

    best = None
    results = []

    for C in range(c_min, c_max + 1):
        # 左右で最低限の点数チェック
        n_left = np.sum(x <= C)
        n_right = np.sum(x > C)
        if n_left < deg + 1 or n_right < 2:
            # 左の多項式係数(deg+1個)を推定するには少なくとも deg+1 点必要
            continue

        rows = []
        for xi in x:
            if xi <= C:
                # 左側: 多項式 (x^deg, x^(deg-1), ..., x, 1) と s=0
                poly_row = [xi**p for p in range(deg, -1, -1)]
                row = poly_row + [0.0]
            else:
                # 右側: y = P(C) + s (xi - C)
                #      P(C) = sum_j p_j C^j
                # 係数としては「C における多項式の値」と「(xi - C)」が効く
                poly_at_C = [C**p for p in range(deg, -1, -1)]
                row = poly_at_C + [xi - C]
            rows.append(row)

        X = np.array(rows, float)
        # 最小二乗解を求める
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        rss = np.sum((y - y_hat)**2)

        # AIC 計算
        k = deg + 2  # 多項式の係数(deg+1) + 右側の傾き s(1)
        aic = n * np.log(rss / n) + 2 * k

        res = dict(C=C, beta=beta, rss=rss, aic=aic)
        results.append(res)

        if best is None or aic < best["aic"]:
            best = res

    return best, results


# ========================================================================================
# n次+1次のフィッティングに対し、適切なコードを以下から選んで実行する(それ以外は消す)。
# ========================================================================================
if __name__ == "__main__":

    # ---- n = 1 （一次 + 一次）----
    best1, all1 = fit_poly_plus_linear_value_continuous(
        x, y, deg=1, c_min=1, c_max=50
    )

    print("=== n=1 (一次 + 一次) ===")
    print(f"Best C = {best1['C']}")
    print(f"AIC    = {best1['aic']:.3f}")
    print("beta (高次から): p1, p0, s")
    print(best1["beta"])
    print()

    # ---- n = 2（二次 + 一次）----
    best2, all2 = fit_poly_plus_linear_value_continuous(
        x, y, deg=2, c_min=1, c_max=50
    )

    print("=== n=2 (二次 + 一次) ===")
    print(f"Best C = {best2['C']}")
    print(f"AIC    = {best2['aic']:.3f}")
    print("beta (高次から): p2, p1, p0, s")
    print(best2["beta"])
    print()

    # ---- n = 3（三次 + 一次）----
    best3, all3 = fit_poly_plus_linear_value_continuous(
        x, y, deg=3, c_min=1, c_max=50
    )

    print("=== n=3 (三次 + 一次) ===")
    print(f"Best C = {best3['C']}")
    print(f"AIC    = {best3['aic']:.3f}")
    print("beta (高次から): p3, p2, p1, p0, s")
    print(best3["beta"])
    print()

    # ---- n = 4（四次 + 一次）----
    best4, all4 = fit_poly_plus_linear_value_continuous(
        x, y, deg=4, c_min=1, c_max=50
    )

    print("=== n=4 (四次 + 一次) ===")
    print(f"Best C = {best4['C']}")
    print(f"AIC    = {best4['aic']:.3f}")
    print("beta (高次から): p4, p3, p2, p1, p0, s")
    print(best4["beta"])
