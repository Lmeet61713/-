# -*- coding: utf-8 -*-
"""
============================================================
项目B：抖音用户「流失」预测
第 3 步：建模与评估（重点，请仔细看注释）
============================================================

"""

import json
import os

import matplotlib
matplotlib.use("Agg")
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

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 以脚本自身所在目录为基准定位文件
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 配置区 ----------------
TRAIN_PATH = os.path.join(BASE_DIR, "data", "训练集特征.csv")
VAL_PATH = os.path.join(BASE_DIR, "data", "验证集特征.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
Y_COL = "是否流失"
# ----------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)


def ks_score(y_true, proba):
    """KS 统计量：正负样本累计分布的最大差距（风控/留存常用）。"""
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float((tpr - fpr).max())


def pick_threshold(y_true, proba):
    """阈值调优：默认 0.5 在类别不平衡时往往不是最优。"""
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


def main():
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
    val = pd.read_csv(VAL_PATH, encoding="utf-8-sig")
    print("训练集:", train.shape, "| 验证集:", val.shape)
    print(f"流失率 - 训练集: {train[Y_COL].mean():.4f} | 验证集: {val[Y_COL].mean():.4f}")

    # ---------- 1. 类别特征：城市目标编码（只在训练集上统计，防止泄露） ----------
    city_rate = train.groupby("用户城市id")[Y_COL].mean()
    global_rate = train[Y_COL].mean()
    for part in (train, val):
        part["城市目标编码"] = part["用户城市id"].map(city_rate).fillna(global_rate)

    # ---------- 2. 准备 X / y ----------
    feature_cols = [
        "行为次数", "活跃天数", "日均行为次数",
        "点赞次数", "点赞率", "完播次数", "完播率",
        "渠道种类数", "观看视频数", "博主数", "音乐数",
        "平均视频时长", "最长视频时长",
        "晚间活跃占比", "凌晨活跃占比",
        "最近活跃距窗口结束天数", "首次活跃距窗口开始天数",
        "城市目标编码",
    ]
    X_train, y_train = train[feature_cols], train[Y_COL]
    X_val, y_val = val[feature_cols], val[Y_COL]
    print("特征数:", len(feature_cols))

    #  训练模型
    models = {
        "基线(全预测多数类)": DummyClassifier(strategy="most_frequent"),
        "逻辑回归(类别加权)": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "随机森林(类别加权)": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    results, curves = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        pred = (proba >= 0.5).astype(int)

        fpr, tpr, _ = roc_curve(y_val, proba)
        precision, recall, _ = precision_recall_curve(y_val, proba)
        curves[name] = (fpr, tpr, precision, recall)

        results.append({
            "模型": name,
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

    #选最优模型（按 PR-AUC） + 阈值调优 + 提升度
    best_name = result_df.sort_values("PR-AUC", ascending=False).iloc[0]["模型"]
    best_model = models[best_name]
    best_proba = best_model.predict_proba(X_val)[:, 1]
    best_f1_th, best_f1, biz_th, biz_p, biz_r = pick_threshold(y_val, best_proba)
    print(f"\n最优模型: {best_name}")
    print(f"最优F1阈值: {best_f1_th:.2f} -> F1 = {best_f1:.4f}")
    print(f"业务阈值(召回>=0.70): {biz_th:.2f} -> 精确率={biz_p:.4f}, 召回率={biz_r:.4f}")

    top_n = max(1, int(len(y_val) * 0.10))
    top_idx = np.argsort(best_proba)[::-1][:top_n]
    top_rate = y_val.iloc[top_idx].mean()
    base_rate = y_val.mean()
    lift = top_rate / base_rate if base_rate > 0 else 0
    print(f"TOP10% 高风险用户流失浓度: {top_rate:.4f} | 全局: {base_rate:.4f} | 提升度 = {lift:.2f} 倍")

    # 画图
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, precision, recall) in curves.items():
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", label="随机猜测")
    axes[0].set_xlabel("假正率 FPR"); axes[0].set_ylabel("真正率 TPR")
    axes[0].set_title("用户流失 - ROC 曲线"); axes[0].legend()
    axes[1].set_xlabel("召回率 Recall"); axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("用户流失 - PR 曲线"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "曲线_流失.png"), dpi=130)
    plt.close(fig)

    # 保存模型与配套文件
    dump(best_model, os.path.join(OUTPUT_DIR, "模型_流失.joblib"))
    with open(os.path.join(OUTPUT_DIR, "特征列_流失.json"), "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "城市目标编码_流失.json"), "w", encoding="utf-8") as f:
        json.dump({"mapping": {float(k): float(v) for k, v in city_rate.items()},
                   "global": float(global_rate)}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "阈值_流失.json"), "w", encoding="utf-8") as f:
        json.dump({"最优F1阈值": best_f1_th, "业务阈值": biz_th}, f, ensure_ascii=False, indent=2)

    # 指标文件 + 结论
    result_df.to_csv(os.path.join(OUTPUT_DIR, "模型对比_流失.csv"), index=False, encoding="utf-8-sig")
    conclusion = (
        f"业务建议：对流失概率高的用户做召回（推送通知/优惠券）。\n"
        f"TOP10% 高风险用户的流失浓度是随机抽取的 {lift:.2f} 倍，\n"
        f"把召回资源集中在这部分用户上，投入产出比最高；\n"
        f"同时可以结合「最近活跃距窗口结束天数」做分层：越久没活跃，越优先触达。"
    )
    with open(os.path.join(OUTPUT_DIR, "指标_流失.txt"), "w", encoding="utf-8") as f:
        f.write("任务：用户流失预测\n")
        f.write("=" * 50 + "\n")
        f.write(result_df.to_string(index=False) + "\n\n")
        f.write(f"最优模型: {best_name}\n")
        f.write(f"最优F1阈值: {best_f1_th:.2f} (F1={best_f1:.4f})\n")
        f.write(f"业务阈值(召回>=0.70): {biz_th:.2f} (精确率={biz_p:.4f}, 召回率={biz_r:.4f})\n")
        f.write(f"TOP10% 提升度: {lift:.2f} 倍\n\n")
        f.write("【业务结论】\n" + conclusion + "\n")
    print("\n【业务结论】\n" + conclusion)
    print("\n全部完成，结果在 outputs/ 目录。")


if __name__ == "__main__":
    main()
