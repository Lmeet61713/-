# -*- coding: utf-8 -*-
"""
============================================================
项目B：抖音用户「流失」预测
第 2 步：特征工程 + 标签构造（本步是"业务定义"的体现）
============================================================


"""

import os

import pandas as pd

# 以脚本自身所在目录为基准定位文件
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 配置区 ----------------
INPUT_PATH = os.path.join(BASE_DIR, "data", "cleaned_logs.csv")   # 第 1 步输出
TRAIN_OUTPUT = os.path.join(BASE_DIR, "data", "训练集特征.csv")   # 第 1 轮 -> 训练集
VAL_OUTPUT = os.path.join(BASE_DIR, "data", "验证集特征.csv")     # 第 2 轮 -> 验证集
# ----------------------------------------


def build_cohort(df, obs_days, perf_days, cohort_name):
    """构造一轮"观察 -> 表现"的样本集。

    参数：
      obs_days  : 观察窗口的日期列表（用这些天的行为构造特征）
      perf_days : 表现窗口的日期列表（看用户是否流失）
    返回：
      用户级 DataFrame，每行一个用户：特征列 + 是否流失标签
    """
    obs = df[df["日期"].isin(obs_days)].copy()
    perf = df[df["日期"].isin(perf_days)]
    perf_users = set(perf["用户id"].unique())   # 表现窗口里还活跃的用户

    obs_start, obs_end = min(obs_days), max(obs_days)

    # 为了算"时段占比"，先给观察窗口加两个 0/1 辅助列
    obs["晚间活跃"] = (obs["小时"] >= 18).astype(int)   # 18-23 点
    obs["凌晨活跃"] = (obs["小时"] < 6).astype(int)      # 0-5 点

    # 按用户分组，把"多条行为记录"汇总成"一个用户画像"
    g = obs.groupby("用户id")
    feat = pd.DataFrame(index=g.size().index)
    feat.index.name = "用户id"

    feat["行为次数"] = g.size()
    feat["活跃天数"] = g["日期"].nunique()
    feat["点赞次数"] = g["是否点赞"].sum()
    feat["完播次数"] = g["是否完播"].sum()
    feat["渠道种类数"] = g["来源id"].nunique()
    feat["观看视频数"] = g["视频id"].nunique()
    feat["博主数"] = g["博主id"].nunique()
    feat["音乐数"] = g["背景音乐id"].nunique()
    feat["平均视频时长"] = g["视频时长"].mean()
    feat["最长视频时长"] = g["视频时长"].max()
    feat["晚间活跃占比"] = g["晚间活跃"].mean()
    feat["凌晨活跃占比"] = g["凌晨活跃"].mean()
    # 新鲜度：最后一次活跃距离观察窗口结束几天。0 表示窗口最后一天还在活跃，越大越危险
    feat["最近活跃距窗口结束天数"] = (obs_end - g["日期"].max()).dt.days
    # 首次活跃距窗口开始几天（区分老用户和窗口中途才出现的新用户）
    feat["首次活跃距窗口开始天数"] = (g["日期"].min() - obs_start).dt.days
    feat["用户城市id"] = g["用户城市id"].first().fillna(-1)

    # 派生占比特征
    feat["日均行为次数"] = feat["行为次数"] / feat["活跃天数"]
    feat["点赞率"] = feat["点赞次数"] / feat["行为次数"]
    feat["完播率"] = feat["完播次数"] / feat["行为次数"]

    # 标签：表现窗口里没出现过 = 流失(1)
    feat["是否流失"] = (~feat.index.isin(perf_users)).astype(int)

    feat = feat.reset_index()
    print(f"[{cohort_name}] 观察 {obs_start.date()}~{obs_end.date()} -> 表现 "
          f"{min(perf_days).date()}~{max(perf_days).date()} | "
          f"样本数={len(feat)}, 流失率={feat['是否流失'].mean():.4f}")
    return feat


def main():
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    df["日期"] = pd.to_datetime(df["日期"])

    # 取最后 10 天做两个轮次（前 30 天数据量太少且采集不完整，不用于建模）
    dates = sorted(df["日期"].unique())
    dates_use = dates[-10:]
    print("使用日期:", [d.date() for d in dates_use])

    # 第 1 轮：观察前 3 天 -> 表现第 4-5 天（训练集）
    train_df = build_cohort(df, dates_use[0:3], dates_use[3:5], "第1轮(训练)")
    # 第 2 轮：观察第 5-7 天 -> 表现第 8-10 天（验证集，严格发生在训练之后）
    val_df = build_cohort(df, dates_use[4:7], dates_use[7:10], "第2轮(验证)")

    train_df.to_csv(TRAIN_OUTPUT, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_OUTPUT, index=False, encoding="utf-8-sig")
    print("\n已保存:")
    print("  训练集:", TRAIN_OUTPUT)
    print("  验证集:", VAL_OUTPUT)


if __name__ == "__main__":
    main()
