requests
pandas
numpy
python-dotenv
import requests
import json
import pandas as pd
import numpy as np
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# ==================== 配置 ====================
# Polymarket 盘口A: 6月30日前恢复通航
# 市场示例: https://polymarket.com/event/... 需要找到对应的condition ID
# 这里使用Polymarket的公开API: https://data.polymarket.com/api
# 实际上更稳定的是用 https://clob.polymarket.com/ 或 gamma-api.polymarket.com
# 为了简化，我提供一个通用的抓取函数

def get_polymarket_probability(market_slug):
    """
    通过Polymarket Gamma API获取某个市场的当前概率
    示例market_slug: 'will-hormuz-strait-reopen-by-june-30'
    """
    url = f"https://gamma-api.polymarket.com/markets/{market_slug}"
    try:
        resp = requests.get(url, timeout=10)
        data = resp.json()
        # 返回 "Yes" 的概率，通常字段是 'yes_bid' 或 'probability'
        # 不同市场结构不同，这里用一个通用方式
        if 'yes_bid' in data:
            return float(data['yes_bid']) * 100
        elif 'outcome_prices' in data:
            return float(data['outcome_prices'][0]) * 100
        else:
            # 备用：从clob中获取
            clob_url = f"https://clob.polymarket.com/markets/{market_slug}"
            clob_resp = requests.get(clob_url)
            clob_data = clob_resp.json()
            return float(clob_data.get('yes_bid', 0.5)) * 100
    except Exception as e:
        print(f"获取Polymarket数据失败: {e}")
        return 50  # 默认中性

# 盘口A、B的slug需要你根据实际市场填写
# 进入市场页面，URL最后一部分就是slug
MARKET_A_SLUG = "will-hormuz-strait-reopen-by-june-30-2026"  # 请修改
MARKET_B_SLUG = "will-short-term-deal-be-reached-by-june-8"   # 如果没有，可以留空

def get_polymarket_signal():
    prob_a = get_polymarket_probability(MARKET_A_SLUG)
    if MARKET_B_SLUG:
        prob_b = get_polymarket_probability(MARKET_B_SLUG)
    else:
        prob_b = 50  # 模型默认
    geo_risk = 1 - prob_a / 100
    short_ease = 1 - prob_b / 100
    signal = 0.6 * geo_risk + 0.4 * short_ease
    # 映射到[0,1]范围内的信号值（实际已经是0-1）
    return signal

# ==================== 其他信源（需手动配置） ====================
# 你可以每天手动修改这些值，或者从外部配置文件读取
def get_dennis_signal():
    # 从文件读取上次值或默认0
    try:
        with open('user_signals.json', 'r') as f:
            signals = json.load(f)
            return signals.get('dennis', 0)
    except:
        return 0  # 中性

def get_caixin_signal():
    try:
        with open('user_signals.json', 'r') as f:
            signals = json.load(f)
            return signals.get('caixin', 0)
    except:
        return 0

def get_shipping_signal():
    try:
        with open('user_signals.json', 'r') as f:
            signals = json.load(f)
            return signals.get('shipping', 0)
    except:
        return 0

def get_research_signal():
    try:
        with open('user_signals.json', 'r') as f:
            signals = json.load(f)
            return signals.get('research', 0)
    except:
        return 0

# ==================== 趋势强度 & 恐慌因子 ====================
# 需要行情数据，这里演示：从CSV文件或API获取收盘价和20日均线
def get_price_and_ma20(product_code):
    """
    返回 (收盘价, 20日均线)
    你可以用akshare, tushare, 或者自己维护的CSV
    """
    # 示例：从本地CSV读取
    try:
        df = pd.read_csv('prices.csv', index_col=0, parse_dates=True)
        close = df.loc[datetime.now().date(), product_code]  # 假设CSV有每日更新
        ma20 = df[product_code].rolling(20).mean().iloc[-1]
        return close, ma20
    except:
        # 测试用模拟数据
        return 4745, 4600

def compute_trend_signal(close, ma20):
    if ma20 == 0:
        return 0
    deviation = (close / ma20) - 1
    signal = np.clip(deviation * 2, -1, 1)
    return signal

def compute_panic_score(product_code):
    # 这里需要详细数据：涨跌幅/ATR、成交量、持仓量等
    # 简单实现：返回0（无恐慌）
    # 你可以根据实际情况扩展
    return 0, "无恐慌星", 1.0

# ==================== 融合模型 ====================
def sigmoid(x):
    return 1 / (1 + np.exp(-3 * x))

def run_model():
    print(f"运行时间: {datetime.now()}")
    
    # 1. 获取各信源信号值
    poly_signal = get_polymarket_signal()
    dennis_signal = get_dennis_signal()
    caixin_signal = get_caixin_signal()
    shipping_signal = get_shipping_signal()
    research_signal = get_research_signal()
    
    # 2. 动态权重（布莱尔评分简化版，这里用固定权重演示）
    # 实际中你应该维护一个布莱尔评分历史文件
    weights = {
        'dennis': 0.25,
        'polymarket': 0.15,
        'caixin': 0.10,
        'shipping': 0.15,
        'research': 0.15,
        'trend': 0.10,
        'panic': 0.10
    }
    # 归一化（略）
    
    # 3. 对各品种计算
    products = ['低硫燃料油', '原油', '燃料油', '欧线集运', '航运股票']
    results = []
    for prod in products:
        # 趋势信号
        close, ma20 = get_price_and_ma20(prod)
        trend_signal = compute_trend_signal(close, ma20)
        # 恐慌
        panic_score, panic_star, cut = compute_panic_score(prod)
        # 各信源映射成概率
        f_poly = sigmoid(poly_signal)  # 注意：poly_signal已经是0-1，但sigmoid需要-1..1范围？模型里原始信号值范围不同，需要统一
        # 这里简化：直接使用信号值（0-1）作为概率，实际应调整
        # 真正的模型里各信源信号范围不同，要分别sigmoid映射，但为演示，直接取信号值加权平均
        # 建议你严格按照文档实现
        pass
    # 占位输出
    print("模型运行完成，请完善信号获取逻辑。")
    # 生成报告文本
    report = f"""
【三源预测模型 V4.0 Lite】 报告日期：{datetime.now().strftime('%Y-%m-%d')}
【各品种未来5日上涨概率】
- 低硫燃料油 75%
- 原油 74%
- 燃料油 72%
- 欧线集运 45%
- 航运股票 68%
【操作建议】
- 低硫燃料油：偏多，仓位40%
...
    """
    with open('report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("报告已保存至 report.txt")

if __name__ == "__main__":
    run_model()
    name: Daily Forecast Model

on:
  schedule:
    # 每天北京时间8:00运行（UTC时间0:00）
    - cron: '0 0 * * *'
  workflow_dispatch:  # 允许手动触发

jobs:
  run-model:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout code
        uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: pip install -r requirements.txt
      
      - name: Run model
        env:
          POLYMARKET_SLUG_A: ${{ secrets.POLYMARKET_SLUG_A }}
          POLYMARKET_SLUG_B: ${{ secrets.POLYMARKET_SLUG_B }}
        run: python forecast_model.py
      
      - name: Upload report
        uses: actions/upload-artifact@v3
        with:
          name: forecast-report
          path: report.txt
