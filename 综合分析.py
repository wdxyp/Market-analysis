import akshare as ak
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import os
from datetime import datetime
from tqdm import tqdm
import time
import random

# 可以根据实际情况调整线程数量，一般建议设置为 CPU 核心数的 2 - 4 倍
MAX_WORKERS = 6


def setup_results_folder():
    """检查 results 文件夹是否存在，不存在则创建"""
    if not os.path.exists('results'):
        os.makedirs('results')
    print("'results' 文件夹已准备好。")


def get_stock_symbols():
    """获取全市场股票代码数据，并添加市场分类信息"""
    print("正在获取全市场股票代码数据...")
    result = pd.DataFrame()
    # 首选：东方财富实时行情（可能触发风控）
    for i in range(8):
        try:
            result = ak.stock_zh_a_spot_em()
            break
        except Exception as e:
            wait = 1.2 * (2 ** i) + random.uniform(0, 0.8)
            print(f"获取失败，准备重试 {i + 1}/8，原因: {e}")
            time.sleep(wait)
    # 回退：尝试其它实时行情接口（如新浪/网易变体），并做列名映射
    if result.empty:
        try:
            if hasattr(ak, "stock_zh_a_spot"):
                alt = ak.stock_zh_a_spot()
            elif hasattr(ak, "stock_zh_a_spot_sina"):
                alt = ak.stock_zh_a_spot_sina()
            else:
                alt = pd.DataFrame()
            if not alt.empty:
                col_map = {}
                if 'symbol' in alt.columns:
                    col_map['symbol'] = '代码'
                if '股票代码' in alt.columns:
                    col_map['股票代码'] = '代码'
                if '代码' not in col_map.values() and '代码' in alt.columns:
                    col_map['代码'] = '代码'
                if 'turnoverratio' in alt.columns:
                    col_map['turnoverratio'] = '换手率'
                if '换手率' in alt.columns:
                    col_map['换手率'] = '换手率'
                if 'changepercent' in alt.columns:
                    col_map['changepercent'] = '涨跌幅'
                if '涨跌幅' in alt.columns:
                    col_map['涨跌幅'] = '涨跌幅'
                if 'amount' in alt.columns:
                    col_map['amount'] = '成交额'
                if '成交额' in alt.columns:
                    col_map['成交额'] = '成交额'
                alt = alt.rename(columns=col_map)
                # 规范股票代码为纯数字（去掉 sh/sz 等前缀）
                if '代码' in alt.columns:
                    alt['代码'] = alt['代码'].astype(str).str.replace(r'^(sh|sz)', '', regex=True)
                result = alt
        except Exception as e:
            print(f"备用接口获取失败: {e}")
    if result.empty or '代码' not in result.columns:
        print("获取全市场股票代码数据失败。")
        return pd.DataFrame(columns=['代码', '成交额', '涨跌幅', '换手率'])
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
    """获取单个股票的行业信息"""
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
    return stock_df[['代码', '成交额', '涨跌幅', '换手率']]


def calculate_ma_and_signals(symbol):
    """
    计算单个股票的均线、MACD、KDJ、RSI指标、连续涨跌幅和买卖信号
    """
    try:
        # 获取股票历史数据(历史行情数据-东财)
        stock_zh_a_hist_df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20250101",
                                                end_date=datetime.now().strftime("%Y%m%d"), adjust="qfq")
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
        den = stock_zh_a_hist_df['high_n'] - stock_zh_a_hist_df['low_n']
        den = den.replace(0, 1e-12)
        stock_zh_a_hist_df['RSV'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['low_n']) / den * 100
        stock_zh_a_hist_df['K'] = stock_zh_a_hist_df['RSV'].ewm(com=2).mean()
        stock_zh_a_hist_df['D'] = stock_zh_a_hist_df['K'].ewm(com=2).mean()
        stock_zh_a_hist_df['J'] = 3 * stock_zh_a_hist_df['K'] - 2 * stock_zh_a_hist_df['D']

        # 计算 RSI 指标
        delta = stock_zh_a_hist_df['收盘'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        loss = loss.replace(0, 1e-12)
        rs = gain / loss
        stock_zh_a_hist_df['RSI'] = 100 - (100 / (1 + rs))

        # 计算连续涨跌幅
        stock_zh_a_hist_df['连续5日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(5)) / \
                                           stock_zh_a_hist_df['收盘'].shift(5)
        stock_zh_a_hist_df['连续10日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(10)) / \
                                           stock_zh_a_hist_df['收盘'].shift(10)
        stock_zh_a_hist_df['连续20日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(20)) / \
                                           stock_zh_a_hist_df['收盘'].shift(20)
        stock_zh_a_hist_df['连续60日涨跌幅'] = (stock_zh_a_hist_df['收盘'] - stock_zh_a_hist_df['收盘'].shift(60)) / \
                                           stock_zh_a_hist_df['收盘'].shift(60)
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
            if stock_zh_a_hist_df['MA5'].iloc[i - 1] <= stock_zh_a_hist_df['MA10'].iloc[i - 1] and \
                    stock_zh_a_hist_df['MA5'].iloc[i] > stock_zh_a_hist_df['MA10'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '短线信号'] = '短线买入'
            elif stock_zh_a_hist_df['MA5'].iloc[i - 1] >= stock_zh_a_hist_df['MA10'].iloc[i - 1] and \
                    stock_zh_a_hist_df['MA5'].iloc[i] < stock_zh_a_hist_df['MA10'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '短线信号'] = '短线卖出'

            # 中线信号判断
            if stock_zh_a_hist_df['MA5'].iloc[i - 1] <= stock_zh_a_hist_df['MA20'].iloc[i - 1] and \
                    stock_zh_a_hist_df['MA5'].iloc[i] > stock_zh_a_hist_df['MA20'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '中线信号'] = '中线买入'
            elif stock_zh_a_hist_df['MA5'].iloc[i - 1] >= stock_zh_a_hist_df['MA20'].iloc[i - 1] and \
                    stock_zh_a_hist_df['MA5'].iloc[i] < stock_zh_a_hist_df['MA20'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '中线信号'] = '中线卖出'

            # 长线信号判断
            if stock_zh_a_hist_df['MA5'].iloc[i - 1] <= stock_zh_a_hist_df['MA60'].iloc[i - 1] and \
                    stock_zh_a_hist_df['MA5'].iloc[i] > stock_zh_a_hist_df['MA60'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '长线信号'] = '长线买入'
            elif stock_zh_a_hist_df['MA5'].iloc[i - 1] >= stock_zh_a_hist_df['MA60'].iloc[i - 1] and \
                    stock_zh_a_hist_df['MA5'].iloc[i] < stock_zh_a_hist_df['MA60'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], '长线信号'] = '长线卖出'

            # MACD 信号判断
            if stock_zh_a_hist_df['DIF'].iloc[i - 1] <= stock_zh_a_hist_df['DEA'].iloc[i - 1] and \
                    stock_zh_a_hist_df['DIF'].iloc[i] > stock_zh_a_hist_df['DEA'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'MACD信号'] = 'MACD金叉'
            elif stock_zh_a_hist_df['DIF'].iloc[i - 1] >= stock_zh_a_hist_df['DEA'].iloc[i - 1] and \
                    stock_zh_a_hist_df['DIF'].iloc[i] < stock_zh_a_hist_df['DEA'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'MACD信号'] = 'MACD死叉'
            # KDJ 信号判断
            if stock_zh_a_hist_df['K'].iloc[i - 1] <= stock_zh_a_hist_df['D'].iloc[i - 1] and \
                    stock_zh_a_hist_df['K'].iloc[i] > stock_zh_a_hist_df['D'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'KDJ信号'] = 'KDJ金叉'
            elif stock_zh_a_hist_df['K'].iloc[i - 1] >= stock_zh_a_hist_df['D'].iloc[i - 1] and \
                    stock_zh_a_hist_df['K'].iloc[i] < stock_zh_a_hist_df['D'].iloc[i]:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'KDJ信号'] = 'KDJ死叉'

            # RSI 信号判断
            if stock_zh_a_hist_df['RSI'].iloc[i - 1] <= 30 and stock_zh_a_hist_df['RSI'].iloc[i] > 30:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'RSI信号'] = 'RSI超卖买入'
            elif stock_zh_a_hist_df['RSI'].iloc[i - 1] >= 70 and stock_zh_a_hist_df['RSI'].iloc[i] < 70:
                stock_zh_a_hist_df.loc[stock_zh_a_hist_df.index[i], 'RSI信号'] = 'RSI超买卖出'

        # 只保留最后一行信号信息和连续涨跌幅
        last_row = stock_zh_a_hist_df.iloc[-1:][
            ['短线信号', '中线信号', '长线信号', 'MACD信号', 'KDJ信号', 'RSI信号', '连续5日涨跌幅', '连续10日涨跌幅',
             '连续20日涨跌幅', '连续60日涨跌幅']]
        last_row['股票代码'] = symbol
        return last_row
    except Exception as e:
        print(f"处理 {symbol} 历史数据时出错: {e}")
        return pd.DataFrame()


def get_single_concept_stocks(concept):
    """获取单个概念板块的成分股信息"""
    try:
        stock_board_concept_cons_em_df = ak.stock_board_concept_cons_em(symbol=concept)
        # 为每个板块的成分股添加板块名称列
        stock_board_concept_cons_em_df['概念板块'] = concept
        return stock_board_concept_cons_em_df[['概念板块', '名称', '代码']]
    except Exception as e:
        print(f"获取 {concept} 概念板块成分股信息时出错: {e}")
        return pd.DataFrame()


def get_concept_stocks():
    # 东方财富-概念板块
    stock_board_concept_name_em_df = ak.stock_board_concept_name_em()
    concepts = stock_board_concept_name_em_df['板块名称']

    # 使用线程池并行获取每个概念板块的成分股信息，并显示进度条
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        concept_dfs = list(tqdm(executor.map(get_single_concept_stocks, concepts), total=len(concepts), desc="获取概念板块成分股信息进度"))

    # 合并所有数据
    valid_concepts = [df for df in concept_dfs if not df.empty]
    all_stocks_df = pd.concat(valid_concepts, ignore_index=True) if valid_concepts else pd.DataFrame(columns=['概念板块', '名称', '代码'])
    return all_stocks_df


def main():
    setup_results_folder()
    # 获取当前时间戳并格式化
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    # 获取股票代码和行情信息（实时行情数据-东财）
    stock_zh_a_spot_em_df = get_stock_symbols()
    if stock_zh_a_spot_em_df.empty:
        print("获取实时行情失败，程序结束。")
        return

    # 使用线程池并行获取行业信息，并显示进度条
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        industry_dfs = list(tqdm(executor.map(get_industry_info, stock_zh_a_spot_em_df['代码']),
                                 total=len(stock_zh_a_spot_em_df['代码']), desc="获取行业信息进度"))

    # 合并所有行业信息 DataFrame
    valid_industry = [df for df in industry_dfs if not df.empty]
    industry_df = pd.concat(valid_industry, ignore_index=True) if valid_industry else pd.DataFrame(columns=['股票代码', '股票名称', '上市时间', '行业', '流通市值'])

    # 获取行情信息 - 实时行情数据-东财
    market_info_df = get_market_info(stock_zh_a_spot_em_df)

    # 使用线程池并行计算均线和信号，并显示进度条
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        signal_dfs = list(tqdm(executor.map(calculate_ma_and_signals, stock_zh_a_spot_em_df['代码']),
                               total=len(stock_zh_a_spot_em_df['代码']), desc="计算均线和信号进度"))

    # 合并所有信号信息 DataFrame
    valid_signal = [df for df in signal_dfs if not df.empty]
    signal_cols = ['短线信号', '中线信号', '长线信号', 'MACD信号', 'KDJ信号', 'RSI信号', '连续5日涨跌幅', '连续10日涨跌幅', '连续20日涨跌幅', '连续60日涨跌幅', '股票代码']
    signal_df = pd.concat(valid_signal, ignore_index=True) if valid_signal else pd.DataFrame(columns=signal_cols)

    # 合并行业信息、行情信息和信号信息，同时加入市场分类信息
    merged_df = pd.merge(industry_df, market_info_df, left_on='股票代码', right_on='代码', how='left')
    merged_df = merged_df.drop('代码', axis=1)
    merged_df = pd.merge(merged_df, signal_df, on='股票代码', how='left')
    merged_df = pd.merge(merged_df, stock_zh_a_spot_em_df[['代码', '市场分类']], left_on='股票代码', right_on='代码',
                         how='left')
    # 去除重复的代码列
    merged_df = merged_df.drop('代码', axis=1)
    # 将市场分类列移动到第一列
    cols = ['市场分类'] + [col for col in merged_df.columns if col != '市场分类']
    merged_df = merged_df[cols]

    # 获取概念板块成分股信息
    concept_stocks_df = get_concept_stocks()
    # 使用类型注释忽略类型检查
    concept_stocks_df = concept_stocks_df.rename(columns=dict(代码='股票代码', 名称='股票名称'))  # type: ignore
    
    # 合并概念板块信息
    final_merged_df = pd.merge(merged_df, concept_stocks_df, on=['股票代码', '股票名称'], how='outer')
    # 调整列顺序，将板块名称列放到行业列后面
    cols = list(final_merged_df.columns)
    if '行业' in cols and '概念板块' in cols:
        industry_index = cols.index('行业')
        cols.remove('概念板块')
        cols.insert(industry_index + 1, '概念板块')
        final_merged_df = final_merged_df[cols]
    # 构建新的包含时间戳的文件名
    new_csv_filename = f'result_{timestamp}.csv'
    new_csv_path = os.path.join('results', new_csv_filename)

    # 保存合并后的 DataFrame 到新的 CSV 文件
    final_merged_df.to_csv(new_csv_path, index=False)
    print(f"合并后的数据已保存到 {new_csv_path}")


if __name__ == "__main__":
    main()
