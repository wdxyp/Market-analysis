
import akshare as ak
import pandas as pd
import os
from datetime import datetime

# 获取东方财富-概念板块数据，包含排名列
stock_board_concept_name_em_df = ak.stock_board_concept_name_em()
concepts = stock_board_concept_name_em_df['板块名称']

stocks = []
for concept in concepts:
    # 东方财富-成份股
    stock_board_concept_cons_em_df = ak.stock_board_concept_cons_em(symbol=concept)
    # 为每个板块的成分股添加板块名称列
    stock_board_concept_cons_em_df['板块名称'] = concept
    # 将处理后的 DataFrame 添加到 stocks 列表中
    stocks.append(stock_board_concept_cons_em_df)

# 为每个板块的成分股添加排名列
rank_dict = stock_board_concept_name_em_df.set_index('板块名称')['排名'].to_dict()
for df in stocks:
    df['排名'] = rank_dict[df['板块名称'].iloc[0]]

# 合并所有数据
all_stocks_df = pd.concat(stocks, ignore_index=True)

# 将合并后的数据保存到excel文件
timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
folder_path = '概念板块成分股'
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
excel_file_path = os.path.join(folder_path, f'概念板块成分股信息_{timestamp}.xlsx')

# 使用 ExcelWriter 将数据保存到不同 sheet
with pd.ExcelWriter(excel_file_path, engine='openpyxl') as writer:
    all_stocks_df.to_excel(writer, sheet_name='成分股数据', index=False)
    stock_board_concept_name_em_df.to_excel(writer, sheet_name='概念板块数据', index=False)

print(f"数据已保存到 {excel_file_path}")

