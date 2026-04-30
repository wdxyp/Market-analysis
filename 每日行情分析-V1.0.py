import akshare as ak
import pandas as pd
from datetime import datetime
import os


def get_stock_list():
    """
    获取全市场股票代码清单
    """
    try:
        # 使用 ak.stock_zh_a_spot_em 接口获取全市场 A 股实时行情数据
        stock_spot = ak.stock_zh_a_spot_em()
        # 提取代码列并重新命名
        return stock_spot[['代码']]
    except Exception as e:
        print(f"获取股票代码清单时出错: {e}")
        return pd.DataFrame(columns=['代码'])


def get_market_board(stock_df):
    """
    根据股票代码判断所属主板、创业板、科创板信息
    """
    def classify_board(row):
        code = row['代码']
        if code.startswith('688'):
            return '科创板'
        elif code.startswith('30'):
            return '创业板'
        elif code.startswith('6') or code.startswith('0') or code.startswith('8'):
            if code.startswith('6'):
                return '沪市主板'
            elif code.startswith('0'):
                return '深市主板'
            else:
                return '北交所'
        else:
            return '未知'

    stock_df['市场板块'] = stock_df.apply(classify_board, axis=1)
    return stock_df


def get_classification_mappings():
    """获取所有分类映射关系"""
    # 申万二级行业
    sw = ak.stock_industry_sw_spot().rename(columns={'行业名称': '申万二级', '成分股代码': '代码'})[['代码', '申万二级']]

    # 板块分类
    industry_names = ak.stock_board_industry_name_em()
    plate_data = []
    for industry in industry_names['板块名称']:
        industry_stocks = ak.stock_board_industry_cons_em(industry)
        industry_stocks['板块'] = industry
        plate_data.append(industry_stocks[['代码', '板块']])
    plate = pd.concat(plate_data).drop_duplicates()

    # 同花顺概念
    concept = ak.stock_board_concept_em().explode('成分股代码').rename(
        columns={'成分股代码': '代码', '概念名称': '概念'}
    )[['代码', '概念']]

    return sw, plate, concept


def main():
    # 获取全市场股票代码清单
    stock_list = get_stock_list()
    # 获取市场板块信息
    stock_with_board = get_market_board(stock_list)
    # 获取分类信息
    tonghuashun_industry, eastmoney_industry, plate_info, concept_info = get_classification_mappings()

    # 合并数据
    merged = stock_with_board.merge(tonghuashun_industry, on='代码', how='left')
    merged = merged.merge(eastmoney_industry, on='代码', how='left')
    merged = merged.merge(plate_info, on='代码', how='left')
    merged = merged.merge(concept_info, on='代码', how='left')

    # 创建结果目录
    result_dir = r'c:\Users\zhengchunji\PycharmProjects\PythonProject\每日行情分析\result'
    os.makedirs(result_dir, exist_ok=True)

    # 生成带时间戳的文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(result_dir, f'股票分类信息_{timestamp}.csv')

    # 保存结果到 CSV 文件
    merged.to_csv(output_path, index=False, encoding='gbk')
    print(f'文件已保存至：{output_path}')


if __name__ == '__main__':
    main()