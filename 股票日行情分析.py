import akshare as ak
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import os
from datetime import datetime
from tqdm import tqdm

# 可以根据实际情况调整线程数量，一般建议设置为 CPU 核心数的 2 - 4 倍
MAX_WORKERS = 12  

def setup_results_folder():
    """检查 results 文件夹是否存在，不存在则创建"""
    if not os.path.exists('results'):
        os.makedirs('results')
    print("'results' 文件夹已准备好。")

def get_stock_symbols():
    """获取全市场股票代码数据，并添加市场分类信息""" # 实时行情数据-东财
    print("正在获取全市场股票代码数据...")
    result = ak.stock_zh_a_spot_em()
    print("全市场股票代码数据获取完成。")
    def classify_market(code):
        if code.startswith('00'):
            return '深市主板'
        elif code.startswith('60'):
            return '沪市主板'
        elif code.startswith('30'):
            return '创业板'
        elif code.startswith('68'):
            return '科创板'
        else:
            return '其他'

    result['市场分类'] = result['代码'].apply(classify_market)
    return result

def get_industry_info(symbol):
    """获取单个股票的行业信息""" #个股信息查询-东财
    try:
        stock_individual_info_em_df = ak.stock_individual_info_em(symbol=symbol)
        # 提取行业信息（个股信息查询-东财）
        market = stock_individual_info_em_df.values[6][1]
        stock_name = stock_individual_info_em_df.values[1][1]
        time_to_market = stock_individual_info_em_df.values[7][1]
        market_equity = stock_individual_info_em_df.values[5][1]
        return pd.DataFrame({
            '股票代码': [symbol],
            '股票名称': [stock_name],
            '上市时间': [time_to_market],
            '行业': [market],
            '流通市值': [market_equity]
        })
    except Exception as e:
        print(f"获取 {symbol} 行业信息时出错: {e}")
        return pd.DataFrame()

def get_market_info(stock_df):
    """获取全市场股票的成交额和涨跌幅信息"""
    return stock_df[['代码', '成交额', '涨跌幅','换手率']]

def calculate_ma_and_signals(symbol):
    """
    计算单个股票的均线、MACD、KDJ、RSI指标、连续涨跌幅和买卖信号
    """
    try:
        # 获取股票历史数据(历史行情数据-东财)
        stock_zh_a_hist_df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20250101", end_date='20250415', adjust="qfq")
        if stock_zh_a_hist_df.empty:
            return pd.DataFrame()

        # 计算5日均线，10日均线，20日均线，60日均线
        stock_zh_a_hist_df['MA5'] = stock_zh_a_hist_df['收盘'].rolling(window=5).mean()
        stock_zh_a_hist_df['MA10'] = stock_zh_a_hist_df['收盘'].rolling(window=10).mean()
        stock_zh_a_hist_df['MA20'] = stock_zh_a_hist_df['收盘'].rolling(window=20).mean()
        stock_zh_a_hist_df['MA60'] = stock_zh_a_hist_df['收盘'].rolling(window=60).mean()

        # 计算 MACD 指标
        short_window = 12
        long_window = 26
        signal_window = 9
        stock_zh_a_hist_df['EMA_short'] = stock_zh_a_hist_df['收盘'].ewm(span=short_window, adjust=False).mean()
        stock_zh_a_hist_df['EMA_long'] = stock_zh_a_hist_df['收盘'].ewm(span=long_window, adjust=False).mean()
        stock_zh_a_hist_df['DIF'] = stock_zh_a_hist_df['EMA_short'] - stock_zh_a_hist_df['EMA_long']
        stock_zh_a_hist_df['DEA'] = stock_zh_a_hist_df['DIF'].ewm(span=signal_window, adjust=False).mean()
        stock_zh_a_hist_df['MACD'] = 2 * (stock_zh_a_hist_df['DIF'] - stock_zh_a_hist_df['DEA'])
        # 计算 KDJ 指标
        n = 9
        stock_zh_a_hist_df['low_n'] = stock_zh_a_hist_df['最低'].rolling(window=n).min()
        stock_zh_a_hist_df['high_n'] = stock_zh_a_hist_df['最高'].rolling(window=n).max()
        stock_zh_a_hist_df['RSV'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['low_n']) / (stock_zh_a_hist_df['high_n'] - stock_zh_a_hist_df['low_n']) * 100
        stock_zh_a_hist_df['K'] = stock_zh_a_hist_df['RSV'].ewm(com=2).mean()
        stock_zh_a_hist_df['D'] = stock_zh_a_hist_df['K'].ewm(com=2).mean()
        stock_zh_a_hist_df['J'] = 3 * stock_zh_a_hist_df['K'] - 2 * stock_zh_a_hist_df['D']

        # 计算 RSI 指标
        delta = stock_zh_a_hist_df['收盘'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        stock_zh_a_hist_df['RSI'] = 100 - (100 / (1 + rs))

        # 计算连续涨跌幅
        stock_zh_a_hist_df['连续5日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(5)) / stock_zh_a_hist_df['收盘'].shift(5)
        stock_zh_a_hist_df['连续10日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(10)) / stock_zh_a_hist_df['收盘'].shift(10)
        stock_zh_a_hist_df['连续20日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(20)) / stock_zh_a_hist_df['收盘'].shift(20)
        stock_zh_a_hist_df['连续60日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(60)) / stock_zh_a_hist_df['收盘'].shift(60)
        # 将连续涨跌幅转换为百分比形式并保留两位小数
        columns = ['连续5日涨跌幅', '连续10日涨跌幅', '连续20日涨跌幅', '连续60日涨跌幅']
        for col in columns:
            stock_zh_a_hist_df[col] = (stock_zh_a_hist_df[col] * 100).map('{:.2f}%'.format)
        # 初始化信号列
        stock_zh_a_hist_df['短线信号'] = ''
        stock_zh_a_hist_df['中线信号'] = ''
        stock_zh_a_hist_df['长线信号'] = ''
        stock_zh_a_hist_df['MACD信号'] = ''
        stock_zh_a_hist_df['KDJ信号'] = ''
        stock_zh_a_hist_df['RSI信号'] = ''

        # 判断均线交叉并记录信号
        for i in range(1, len(stock_zh_a_hist_df)):
            # 短线信号判断
            if stock_zh_a_hist_df['MA5'].iloc[i - 1] <= stock_zh_a_hist_df['MA10'].iloc[i - 1] and stock_zh_a_hist_df['MA5'].iloc[i] > stock_zh_a_hist_df['MA10'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '短线信号'] = '短线买入'
            elif stock_zh_a_hist_df['MA5'].iloc[i - 1] >= stock_zh_a_hist_df['MA10'].iloc[i - 1] and stock_zh_a_hist_df['MA5'].iloc[i] < stock_zh_a_hist_df['MA10'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '短线信号'] = '短线卖出'

            # 中线信号判断
            if stock_zh_a_hist_df['MA5'].iloc[i - 1] <= stock_zh_a_hist_df['MA20'].iloc[i - 1] and stock_zh_a_hist_df['MA5'].iloc[i] > stock_zh_a_hist_df['MA20'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '中线信号'] = '中线买入'
            elif stock_zh_a_hist_df['MA5'].iloc[i - 1] >= stock_zh_a_hist_df['MA20'].iloc[i - 1] and stock_zh_a_hist_df['MA5'].iloc[i] < stock_zh_a_hist_df['MA20'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '中线信号'] = '中线卖出'

            # 长线信号判断
            if stock_zh_a_hist_df['MA5'].iloc[i - 1] <= stock_zh_a_hist_df['MA60'].iloc[i - 1] and stock_zh_a_hist_df['MA5'].iloc[i] > stock_zh_a_hist_df['MA60'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '长线信号'] = '长线买入'
            elif stock_zh_a_hist_df['MA5'].iloc[i - 1] >= stock_zh_a_hist_df['MA60'].iloc[i - 1] and stock_zh_a_hist_df['MA5'].iloc[i] < stock_zh_a_hist_df['MA60'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '长线信号'] = '长线卖出'

            # MACD 信号判断
            if stock_zh_a_hist_df['DIF'].iloc[i - 1] <= stock_zh_a_hist_df['DEA'].iloc[i - 1] and stock_zh_a_hist_df['DIF'].iloc[i] > stock_zh_a_hist_df['DEA'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'MACD信号'] = 'MACD金叉'
            elif stock_zh_a_hist_df['DIF'].iloc[i - 1] >= stock_zh_a_hist_df['DEA'].iloc[i - 1] and stock_zh_a_hist_df['DIF'].iloc[i] < stock_zh_a_hist_df['DEA'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'MACD信号'] = 'MACD死叉'
            # KDJ 信号判断
            if stock_zh_a_hist_df['K'].iloc[i - 1] <= stock_zh_a_hist_df['D'].iloc[i - 1] and stock_zh_a_hist_df['K'].iloc[i] > stock_zh_a_hist_df['D'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'KDJ信号'] = 'KDJ金叉'
            elif stock_zh_a_hist_df['K'].iloc[i - 1] >= stock_zh_a_hist_df['D'].iloc[i - 1] and stock_zh_a_hist_df['K'].iloc[i] < stock_zh_a_hist_df['D'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'KDJ信号'] = 'KDJ死叉'

            # RSI 信号判断
            if stock_zh_a_hist_df['RSI'].iloc[i - 1] <= 30 and stock_zh_a_hist_df['RSI'].iloc[i] > 30:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'RSI信号'] = 'RSI超卖买入'
            elif stock_zh_a_hist_df['RSI'].iloc[i - 1] >= 70 and stock_zh_a_hist_df['RSI'].iloc[i] < 70:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'RSI信号'] = 'RSI超买卖出'

        # 只保留最后一行信号信息和连续涨跌幅
        last_row = stock_zh_a_hist_df.iloc[-1:][['短线信号', '中线信号', '长线信号', 'MACD信号','KDJ信号', 'RSI信号','连续5日涨跌幅', '连续10日涨跌幅', '连续20日涨跌幅', '连续60日涨跌幅']]
        last_row['股票代码'] = symbol
        return last_row
    except Exception as e:
        print(f"处理 {symbol} 历史数据时出错: {e}")
        return pd.DataFrame()

def main():
    setup_results_folder()
    # 获取当前时间戳并格式化
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    # 获取股票代码和行情信息（实时行情数据-东财）
    stock_zh_a_spot_em_df = get_stock_symbols()

    # 使用线程池并行获取行业信息，并显示进度条
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        industry_dfs = list(tqdm(executor.map(get_industry_info, stock_zh_a_spot_em_df['代码']), total=len(stock_zh_a_spot_em_df['代码']), desc="获取行业信息进度"))

    # 合并所有行业信息 DataFrame
    industry_df = pd.concat([df for df in industry_dfs if not df.empty], ignore_index=True)

    # 获取行情信息 - 实时行情数据-东财
    market_info_df = get_market_info(stock_zh_a_spot_em_df)

    # 使用线程池并行计算均线和信号，并显示进度条
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        signal_dfs = list(tqdm(executor.map(calculate_ma_and_signals, stock_zh_a_spot_em_df['代码']), total=len(stock_zh_a_spot_em_df['代码']), desc="计算均线和信号进度"))

    # 合并所有信号信息 DataFrame
    signal_df = pd.concat([df for df in signal_dfs if not df.empty], ignore_index=True)

    # 合并行业信息、行情信息和信号信息，同时加入市场分类信息
    merged_df = pd.merge(industry_df, market_info_df, left_on='股票代码', right_on='代码', how='left')
    merged_df = merged_df.drop('代码', axis=1)
    merged_df = pd.merge(merged_df, signal_df, on='股票代码', how='left')
    merged_df = pd.merge(merged_df, stock_zh_a_spot_em_df[['代码', '市场分类']], left_on='股票代码', right_on='代码', how='left')
    # 去除重复的代码列
    merged_df = merged_df.drop('代码', axis=1)
    # 将市场分类列移动到第一列
    cols = ['市场分类'] + [col for col in merged_df.columns if col != '市场分类']
    merged_df = merged_df[cols]
    # 构建新的包含时间戳的文件名
    new_csv_filename = f'result_{timestamp}.csv'
    new_csv_path = os.path.join('results', new_csv_filename)

    # 保存合并后的 DataFrame 到新的 CSV 文件
    merged_df.to_csv(new_csv_path, index=False)
    print(merged_df)

if __name__ == "__main__":
    main()