# -*- coding: utf-8 -*-
"""
============================================================
项目B：抖音用户「流失」预测
第 1 步：数据清洗
============================================================


"""

import os

import pandas as pd

# 以脚本自身所在目录为基准定位文件
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 配置区 ----------------
DATA_PATH = os.path.join(BASE_DIR, "data", "douyin_dataset.csv")   # 原始行为日志
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "cleaned_logs.csv")   # 清洗后的输出
# ----------------------------------------

# 原始英文列名 -> 中文业务名（学完一遍就认识这些字段了）
RENAME_MAP = {
    "Unnamed: 0": "序号",
    "uid": "用户id",
    "user_city": "用户城市id",
    "item_id": "视频id",
    "author_id": "博主id",
    "item_city": "视频城市id",
    "channel": "来源id",
    "finish": "是否完播",
    "like": "是否点赞",
    "music_id": "背景音乐id",
    "duration_time": "视频时长",
    "real_time": "播放时间",
    "H": "小时",
    "date": "日期",
}


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    print("原始数据形状:", df.shape)

    # 1. 列名改成中文，方便理解
    df = df.rename(columns=RENAME_MAP)
    df = df.drop(columns=["序号"])   # 这是原始索引，没有业务含义

    # 2. 类型转换
    df["播放时间"] = pd.to_datetime(df["播放时间"], errors="coerce")
    df["日期"] = pd.to_datetime(df["日期"], errors="coerce")
    df["小时"] = df["小时"].astype(int)

    # 3. 去重 + 去缺失（行为日志里这两类问题最常见）
    print("重复行数:", df.duplicated().sum())
    df = df.drop_duplicates()
    df = df.dropna(subset=["用户id", "日期"])

    # 4. 查看数据覆盖情况：每天有多少条记录
    daily = df.groupby(df["日期"].dt.date).size()
    print("\n每日记录数（前 3 天 / 后 3 天）:")
    print(pd.concat([daily.head(3), daily.tail(3)]).to_string())
    print("日期范围:", df["日期"].min(), "->", df["日期"].max())
    print("用户数:", df["用户id"].nunique())

    # 5. 保存
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("\n已保存:", OUTPUT_PATH, "| 形状:", df.shape)


if __name__ == "__main__":
    main()
