# -*- coding: utf-8 -*-
"""
============================================================
项目A：天猫订单「转化 + 风控」预测
第 4 步：模型落地 —— 预测一笔新订单
============================================================


"""

import json
import os

import numpy as np
import pandas as pd
from joblib import load

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def load_artifacts(task_name):
    """加载第 3 步保存的所有产物。"""
    model = load(os.path.join(OUTPUT_DIR, f"模型_{task_name}.joblib"))
    with open(os.path.join(OUTPUT_DIR, f"特征列_{task_name}.json"), "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    with open(os.path.join(OUTPUT_DIR, f"省份目标编码_{task_name}.json"), "r", encoding="utf-8") as f:
        enc = json.load(f)
        province_mapping = enc["mapping"]   # {省份: 历史标签均值}
        global_rate = enc["global"]          # 没见过省份的兜底值
    with open(os.path.join(OUTPUT_DIR, f"阈值_{task_name}.json"), "r", encoding="utf-8") as f:
        threshold = json.load(f)["业务阈值"]
    return model, feature_cols, province_mapping, global_rate, threshold


def build_features(total_amount, province, create_time, province_mapping, global_rate):
    """
    把一笔新订单的原始信息做个预处理
    """
    create_time = pd.to_datetime(create_time)
    return {
        "总金额": total_amount,
        "金额对数": float(np.log1p(total_amount)),
        "创建小时": create_time.hour,
        "创建星期": create_time.dayofweek,
        "是否周末": int(create_time.dayofweek in (5, 6)),
        # 目标编码：查训练时保存的映射表，查不到就用全局均值
        "省份目标编码": float(province_mapping.get(str(province), global_rate)),
    }


def predict_order(task_name, total_amount, province, create_time):
    """预测一笔订单，返回概率 + 业务建议。"""
    model, feature_cols, province_mapping, global_rate, threshold = load_artifacts(task_name)
    row = build_features(total_amount, province, create_time, province_mapping, global_rate)
    proba = model.predict_proba(pd.DataFrame([row]))[0][1]

    if "转化" in task_name:
        # 转化风险任务：概率 = 不会付款的概率；越高越危险，越该催付
        action = "建议催付（短信/推送提醒付款）" if proba >= threshold else "正常，无需干预"
        advice = f"预测未支付概率 {proba:.2%}，{action}（业务阈值 {threshold:.2f}）"
    else:
        # 风控任务：概率 = 会退款的概率；概率越高越危险，越该审核
        action = "建议风控标记 / 人工审核" if proba >= threshold else "低风险，正常放行"
        advice = f"预测退款概率 {proba:.2%}，{action}（业务阈值 {threshold:.2f}）"
    return proba, advice


def demo():
    print("=" * 60)
    print("示例1：一笔 599 元、浙江、晚上 22 点创建的订单")
    print("=" * 60)
    for task in ["转化风险", "退款风控"]:
        proba, advice = predict_order(task, 599.0, "浙江", "2020-02-20 22:00:00")
        print(f"[{task}] " + advice)

    print()
    print("=" * 60)
    print("示例2：一笔 19 元、安徽、凌晨 1 点创建的订单")
    print("=" * 60)
    for task in ["转化风险", "退款风控"]:
        proba, advice = predict_order(task, 19.0, "安徽", "2020-02-20 01:00:00")
        print(f"[{task}] " + advice)


if __name__ == "__main__":
    demo()
