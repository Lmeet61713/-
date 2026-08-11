# -*- coding: utf-8 -*-
"""
============================================================
项目A：天猫订单「转化 + 风控」预测
第 3 步：建模与评估（本项目的重点，请仔细看注释）
============================================================

"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接保存图片
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# 中文显示（Windows 下 SimHei 一般都有）
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 以脚本自身所在目录为基准定位文件
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 配置区 ----------------
INPUT_PATH = os.path.join(BASE_DIR, "data", "features.csv")   # 第 2 步的输出
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TRAIN_RATIO = 0.7                  # 前 70% 时间做训练
# 两个任务共享同一套流程，各自训练和保存
TASKS = {
    "转化风险": "是否未支付",   # 预测"下单但不付款"的风险（催付对象）
    "退款风控": "是否退款",     # 预测订单是否退款（风控对象）
}
# ----------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


def ks_score(y_true, proba):
    """
    KS风控
    """
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float((tpr - fpr).max())


def pick_threshold(y_true, proba):
    """
    阈值调优：默认阈值 0.5 在类别不平衡时往往不是最优的。
    返回两个阈值：
    1. 最优 F1 阈值：验证集上 F1 最大的切分点（追求精确率和召回率平衡）；
    2. 业务阈值：在"召回率 >= 0.70"的约束下，取精确率最高的切分点
       （业务上希望别漏掉太多风险单，同时尽量少误伤正常单）。
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    best_f1, best_f1_th = 0.0, 0.5
    biz_precision, biz_th, biz_recall = 0.0, 0.5, 0.0
    for th in thresholds:
        pred = (proba >= th).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_f1_th = f1, float(th)
        r = recall_score(y_true, pred, zero_division=0)
        p = precision_score(y_true, pred, zero_division=0)
        if r >= 0.70 and p > biz_precision:
            biz_precision, biz_th, biz_recall = p, float(th), r
    return best_f1_th, best_f1, biz_th, biz_precision, biz_recall


def evaluate_and_save(task_name, y_col):
    """对一个任务（转化 / 风控）走完整流程。"""
    print("\n" + "=" * 70)
    print(f"任务：{task_name}（预测{y_col}）")
    print("=" * 70)

    # ---------- 按时间切分 ----------
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    df["订单创建时间"] = pd.to_datetime(df["订单创建时间"]) #
    df = df.sort_values("订单创建时间").reset_index(drop=True)  # 按时间排序
    split_idx = int(len(df) * TRAIN_RATIO)  # 取前百分之70
    train = df.iloc[:split_idx].copy()  # 7:3
    val = df.iloc[split_idx:].copy()  # 剩余的 30% 作为验证集
    print(f"训练集: {len(train)} 行 ({train['订单创建时间'].min()} ~ {train['订单创建时间'].max()})")
    print(f"验证集: {len(val)} 行 ({val['订单创建时间'].min()} ~ {val['订单创建时间'].max()})")
    print(f"正样本比例 - 训练集: {train[y_col].mean():.4f} | 验证集: {val[y_col].mean():.4f}")

    # ---------- 类别特征处理：目标编码（防止泄露） ----------
    # 目标编码 = 用"该省份历史平均标签值"替换省份字符串。
    # 关键点：统计量只能在训练集上算，再映射给训练集和验证集，
    # 否则验证集的信息会漏进训练过程。验证集里没见过的省份，用全局均值兜底。
    province_rate = train.groupby("省份")[y_col].mean()  # 这里y_col是目标变量
    global_rate = train[y_col].mean()
    for part in (train, val):
        part["省份目标编码"] = part["省份"].map(province_rate).fillna(global_rate)

    # ---------- 准备 X / y ----------
    feature_cols = ["总金额", "金额对数", "创建小时", "创建星期", "是否周末", "省份目标编码"]
    X_train, y_train = train[feature_cols], train[y_col]
    X_val, y_val = val[feature_cols], val[y_col]
    print("特征:", feature_cols)

    # ---------- 训练 3 个模型 ----------
    # 基线：全部预测多数类。它的作用不是"能用"，而是当参照系——
    # 任何模型如果连基线都打不过，说明白做了。
    # 类别加权 class_weight="balanced"：让少数类的错分代价更高，
    # 是解决类别不平衡最简单有效的一招（比 SMOTE 更常用）。
    models = {
        "基线(全预测多数类)": DummyClassifier(strategy="most_frequent"),
        "逻辑回归(类别加权)": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "随机森林(类别加权)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }

    results, curves = [], {}    # 存储结果和曲线数据
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]   # 取"正类"概率，二分类
        pred = (proba >= 0.5).astype(int)

        fpr, tpr, _ = roc_curve(y_val, proba)
        precision, recall, _ = precision_recall_curve(y_val, proba)
        curves[name] = (fpr, tpr, precision, recall)

        results.append({
            "模型": name,
            # 准确率仅供参考：正样本只有 20% 左右时，"全预测0"也能有 80% 准确率，
            # 所以它不能单独当评价标准，下面几个指标才是重点。
            "准确率": round(accuracy_score(y_val, pred), 4),
            "AUC": round(roc_auc_score(y_val, proba), 4),
            "PR-AUC": round(average_precision_score(y_val, proba), 4),
            "KS": round(ks_score(y_val, proba), 4),
            "精确率": round(precision_score(y_val, pred, zero_division=0), 4),
            "召回率": round(recall_score(y_val, pred, zero_division=0), 4),
            "F1": round(f1_score(y_val, pred, zero_division=0), 4),
        })
        print(f"  已训练: {name}")

    result_df = pd.DataFrame(results)
    print("\n【模型对比】（验证集，默认阈值0.5）")
    print(result_df.to_string(index=False))



    # ---------- 选出最优模型（按 PR-AUC，因为它对类别不平衡更敏感） ----------
    best_name = result_df.sort_values("PR-AUC", ascending=False).iloc[0]["模型"]
    best_model = models[best_name]
    best_proba = best_model.predict_proba(X_val)[:, 1]
    print(f"\n最优模型: {best_name}")

    # 阈值调优
    best_f1_th, best_f1, biz_th, biz_p, biz_r = pick_threshold(y_val, best_proba)   #
    print(f"最优F1阈值: {best_f1_th:.2f} -> F1 = {best_f1:.4f}")                            # 0.5
    print(f"业务阈值(召回>=0.70): {biz_th:.2f} -> 精确率={biz_p:.4f}, 召回率={biz_r:.4f}")      # 0.7


    # 把验证集按预测概率从高到低排序，只看风险最高的前 10% 订单，
    # 看它们里面正样本的浓度是随机抽取的几倍
    top_n = max(1, int(len(y_val) * 0.10))
    top_idx = np.argsort(best_proba)[::-1][:top_n]      # 取概率最高的前10%订单
    top_rate = y_val.iloc[top_idx].mean()            # 计算这些订单中正样本的浓度
    base_rate = y_val.mean()                           # 计算全局正样本浓度
    lift = top_rate / base_rate if base_rate > 0 else 0
    print(f"TOP10% 风险订单中正样本浓度: {top_rate:.4f} | 全局浓度: {base_rate:.4f} | 提升度 = {lift:.2f} 倍")

    #  画图：ROC 和 PR 曲线
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, precision, recall) in curves.items():
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", label="随机猜测")
    axes[0].set_xlabel("假正率 FPR"); axes[0].set_ylabel("真正率 TPR")
    axes[0].set_title(f"{task_name} - ROC 曲线"); axes[0].legend()
    axes[1].set_xlabel("召回率 Recall"); axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title(f"{task_name} - PR 曲线"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"曲线_{task_name}.png"), dpi=130)
    plt.close(fig)

   # @保存模型
    dump(best_model, os.path.join(OUTPUT_DIR, f"模型_{task_name}.joblib"))
    with open(os.path.join(OUTPUT_DIR, f"特征列_{task_name}.json"), "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)
    # 目标编码表也要保存：预测新订单时要用同一张表，否则训练/预测特征不一致（train-serve skew）
    with open(os.path.join(OUTPUT_DIR, f"省份目标编码_{task_name}.json"), "w", encoding="utf-8") as f:
        json.dump({"mapping": {str(k): float(v) for k, v in province_rate.items()},
                   "global": float(global_rate)}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, f"阈值_{task_name}.json"), "w", encoding="utf-8") as f:
        json.dump({"最优F1阈值": best_f1_th, "业务阈值": biz_th}, f, ensure_ascii=False, indent=2)

    #  指标文件 + 结论
    result_df.to_csv(os.path.join(OUTPUT_DIR, f"模型对比_{task_name}.csv"), index=False, encoding="utf-8-sig")
    if "转化" in task_name:
        conclusion = (
            f"业务建议：对未支付概率高的订单做催付（短信/推送）。\n"
            f"在未支付率 {base_rate:.1%} 的背景下，把催付资源集中在 TOP10% 高风险订单上，\n"
            f"其未支付浓度是随机抽取的 {lift:.2f} 倍，投入产出比更高。"
        )
    else:
        conclusion = (
            f"业务建议：对退款概率高的订单做风控标记/人工审核。\n"
            f"TOP10% 高风险订单可捕获 {lift:.2f} 倍于随机的退款，优先审核这部分订单最划算。"
        )
    with open(os.path.join(OUTPUT_DIR, f"指标_{task_name}.txt"), "w", encoding="utf-8") as f:
        f.write(f"任务：{task_name}\n")
        f.write("=" * 50 + "\n")
        f.write(result_df.to_string(index=False) + "\n\n")
        f.write(f"最优模型: {best_name}\n")
        f.write(f"最优F1阈值: {best_f1_th:.2f} (F1={best_f1:.4f})\n")
        f.write(f"业务阈值(召回>=0.70): {biz_th:.2f} (精确率={biz_p:.4f}, 召回率={biz_r:.4f})\n")
        f.write(f"TOP10% 提升度: {lift:.2f} 倍\n\n")
        f.write("【业务结论】\n" + conclusion + "\n")
    print("\n【业务结论】\n" + conclusion)


if __name__ == "__main__":
    for task, y_col in TASKS.items():
        evaluate_and_save(task, y_col)
    print("\n全部完成，结果在 outputs/ 目录。")
