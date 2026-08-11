
"""
============================================================
项目A：天猫订单「转化 + 风控」预测
第 1 步：数据清洗与标签定义
============================================================

"""

import os

import pandas as pd

# 以脚本自身所在目录为基准定位文件（这样无论从哪里运行都不会跑错路径）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- 配置区（改这里即可） ----------------
DATA_PATH = os.path.join(BASE_DIR, "data", "tmall_order_report.csv")   # 原始订单数据
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "cleaned_orders.csv")     # 清洗后的输出
# ----------------------------------------------------

os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)


def load_csv(path):
    """读取 CSV，自动兼容 utf-8 和 gbk 两种编码。"""
    for enc in ("utf-8-sig", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文件编码：" + path)


def main():
    df = load_csv(DATA_PATH)
    print("原始数据形状:", df.shape)

    # 1. 列名规范化：去掉首尾空格（原始列名里带了空格）
    df.columns = [c.strip() for c in df.columns]
    print("列名:", df.columns.tolist())

    # 2. 时间解析
    # errors="coerce" 表示解析失败就变成 NaT（缺失时间），而不是直接报错。
    df["订单创建时间"] = pd.to_datetime(df["订单创建时间"], errors="coerce")
    df["订单付款时间"] = pd.to_datetime(df["订单付款时间"], errors="coerce")

    # 3. 标签定义（业务问题的核心，请重点理解这里）
    # ------------------------------------------------------------
    # 转化标签：是否支付。
    #   业务判断标准：买家实际支付金额 > 0 并且有付款时间，才算真的付了钱。
    #   金额为 0 或没有付款时间，都算「下单但未支付」。
    df["是否支付"] = ((df["买家实际支付金额"] > 0) & df["订单付款时间"].notna()).astype(int)

    # 风控标签：是否退款。退款金额 > 0 就算发生过退款。
    df["是否退款"] = (df["退款金额"] > 0).astype(int)
    # ------------------------------------------------------------
    # 补充一个"转化风险"标签：是否未支付。
    # 业务上我们真正想抓的是"下单却不付款"的订单（好去做催付），
    # 所以建模时统一把"坏事件"当正样本：高概率 = 高风险，方向一致。
    df["是否未支付"] = 1 - df["是否支付"]

    # 4. 派生业务字段：从下单到付款的间隔（分钟）。
    #    注意：只有支付了的订单才有这个值，未支付订单是 NaN —— 这是合理缺失，不是数据错误。
    df["支付间隔分钟"] = (df["订单付款时间"] - df["订单创建时间"]).dt.total_seconds() / 60

    # 5. 去掉创建时间解析失败的行（后面特征和切分都依赖时间）
    before = len(df)
    df = df.dropna(subset=["订单创建时间"])
    print(f"删除创建时间无效的行: {before - len(df)} 行")

    # 6. 检查正样本比例（类别是否平衡，第 3 步建模时要针对性地处理）
    print("\n【标签分布】")
    for col in ["是否支付", "是否退款"]:
        rate = df[col].mean()
        print(f"{col}: 正样本(1)比例 = {rate:.4f}, 负样本(0)比例 = {1 - rate:.4f}")
    print("是否未支付(转化风险): 正样本比例 =", round(df["是否未支付"].mean(), 4))

    # 7. 保存
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("\n已保存:", OUTPUT_PATH, "| 形状:", df.shape)


if __name__ == "__main__":
    main()
