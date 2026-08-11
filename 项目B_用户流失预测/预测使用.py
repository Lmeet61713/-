# -*- coding: utf-8 -*-
"""
============================================================
项目B：抖音用户「流失」预测
第 4 步：模型落地 —— 对一批用户批量打分
============================================================


"""

import json
import os

import pandas as pd
from joblib import load

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def main():
    # 加载模型和配套文件
    model = load(os.path.join(OUTPUT_DIR, "模型_流失.joblib"))
    with open(os.path.join(OUTPUT_DIR, "特征列_流失.json"), "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    with open(os.path.join(OUTPUT_DIR, "城市目标编码_流失.json"), "r", encoding="utf-8") as f:
        enc = json.load(f)
        city_mapping, global_rate = enc["mapping"], enc["global"]
    with open(os.path.join(OUTPUT_DIR, "阈值_流失.json"), "r", encoding="utf-8") as f:
        threshold = json.load(f)["业务阈值"]

    # 读取一批"今天的用户画像"（这里用验证集特征模拟）
    val = pd.read_csv(os.path.join(BASE_DIR, "data", "验证集特征.csv"), encoding="utf-8-sig")
    # "城市目标编码"不在原始特征文件里，需要用训练时保存的编码表现算
    raw_cols = [c for c in feature_cols if c != "城市目标编码"]
    X = val[raw_cols].copy()
    # 预测时要使用训练时保存的城市编码表，而不是重新统计（train-serve skew 的防范）
    X["城市目标编码"] = val["用户城市id"].map(city_mapping).fillna(global_rate)

    val["流失概率"] = model.predict_proba(X[feature_cols])[:, 1]

    # 生成"运营召回名单"：概率 >= 业务阈值的用户
    val["建议动作"] = val["流失概率"].apply(
        lambda p: "推送召回（通知/优惠券）" if p >= threshold else "正常观察"
    )
    recall_list = val[val["建议动作"] == "推送召回（通知/优惠券）"]
    print(f"验证集用户数: {len(val)}, 其中建议召回: {len(recall_list)} 人 "
          f"({len(recall_list) / len(val):.1%})")

    #  展示名单示例：风险最高的 3 个用户 + 最安全的 2 个用户
    cols = ["用户id", "流失概率", "建议动作"]
    print("\n【风险最高 TOP3】")
    print(val.sort_values("流失概率", ascending=False)[cols].head(3).to_string(index=False))
    print("\n【最安全 TOP2】")
    print(val.sort_values("流失概率")[cols].head(2).to_string(index=False))


if __name__ == "__main__":
    main()
