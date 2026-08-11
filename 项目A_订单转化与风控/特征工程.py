# -*- coding: utf-8 -*-
"""
============================================================
项目A：天猫订单「转化 + 风控」预测
第 2 步：特征工程
============================================================

"""

import os

import numpy as np
import pandas as pd

# 以脚本自身所在目录为基准定位文件
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 配置区 ----------------
INPUT_PATH = os.path.join(BASE_DIR, "data", "cleaned_orders.csv")   # 第 1 步的输出
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "features.csv")        # 本步输出
# ----------------------------------------


def main():
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    df["订单创建时间"] = pd.to_datetime(df["订单创建时间"])
    print("输入形状:", df.shape)


    df = df.rename(columns={"收货地址": "省份"})

    # 1. 金额特征
    # 总金额直接当数值特征；再取对数（log1p）压缩大金额的数值差异，
    # 否则一笔 10000 元的订单会把模型的梯度/距离尺度带偏。
    df["金额对数"] = np.log1p(df["总金额"])

    # 2. 时间特征（从下单时间拆出来）
    df["创建小时"] = df["订单创建时间"].dt.hour      # 0-23
    df["创建星期"] = df["订单创建时间"].dt.dayofweek  # 0=周一 ... 6=周日
    df["是否周末"] = df["创建星期"].isin([5, 6]).astype(int)

    # 3. 类别特征：省份保留字符串，交给第 3 步做"目标编码"
    # 订单编号只是唯一标识，不是特征（模型无法从编号里学到规律），仅保留用于追溯。

    # 4. 挑选最终建模要用到的列并保存
    keep_cols = [
        "订单编号",          # 追溯用，不参与建模
        "订单创建时间",       # 第 3 步做时间切分用
        "省份",              # 第 3 步做目标编码用
        "总金额", "金额对数",
        "创建小时", "创建星期", "是否周末",
        "是否支付", "是否未支付", "是否退款",  # 标签 y（是否支付仅作参照）
    ]
    df = df[keep_cols]
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("已保存:", OUTPUT_PATH, "| 形状:", df.shape)
    print("特征列:", [c for c in keep_cols if c not in ("订单编号", "订单创建时间", "是否支付", "是否退款")])


if __name__ == "__main__":
    main()
