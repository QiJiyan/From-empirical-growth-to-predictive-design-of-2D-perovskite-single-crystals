import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# ====================== 参数设置 ======================
file_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\RDKit_1+2+3_More.xlsx'
target_sheet = 1  # 第二个sheet（索引从0开始）
output_file_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\RDKit_Features_More_Pearson.xlsx'  # 输出文件路径
thickness_col = 'Thickness'  # 目标列名称（需与Excel中实际列名一致）

# ====================== 解决英文显示问题 ======================
# 使用支持英文的默认字体（避免中文乱码）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 常用英文字体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# ====================== 读取数据 ======================
try:
    # 读取原始文件的第二个sheet数据（第一行作为表头）
    df = pd.read_excel(file_path, sheet_name=target_sheet, header=0)
except Exception as e:
    raise RuntimeError(f"读取原始文件失败: {str(e)}")

# ====================== 处理无用索引列（如'Unnamed: 0'） ======================
# 检查并删除常见的无用索引列（可能由Excel索引或合并单元格导致）
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
    print("已删除无用索引列 'Unnamed: 0'")

# ====================== 过滤非数值列 ======================
# 仅保留数值类型列（皮尔逊相关系数要求所有列均为数值）
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
non_numeric_cols = [col for col in df.columns if col not in numeric_cols]

if non_numeric_cols:
    # 删除非数值列（可根据需求调整，若需保留某些非数值列需额外处理）
    df = df[numeric_cols]
    print(f"已删除非数值列: {non_numeric_cols}")

# ====================== 验证目标列是否存在 ======================
if thickness_col not in df.columns:
    raise ValueError(f"未找到目标列 '{thickness_col}'，请检查原始文件列名")

# ====================== 重命名列名为英文（如果原始列名是中文） ======================
# 注意：如果原始列名已经是英文，此步骤可跳过
# 示例：假设原始列名包含中文，需要手动映射为英文（根据实际情况修改）
# df.rename(columns={
#     '原始中文列名1': 'Feature1',
#     '原始中文列名2': 'Feature2',
#     # 添加更多列名映射...
# }, inplace=True)

# ====================== 确定需要计算的列（除首尾列外的中间列） ======================
all_columns = df.columns.tolist()
# 若首尾列是非数值列已被删除，需重新确认中间列范围（这里假设用户原需求不变）
middle_columns = all_columns[1:-1]  # 中间列（第一列之后到最后一列之前）

# 若中间列为空（如删除后只剩首尾列），需调整逻辑
if not middle_columns:
    # 备选方案：计算所有数值列与Thickness的相关系数（包括首尾列）
    middle_columns = [col for col in all_columns if col != thickness_col]

# ====================== 计算皮尔逊相关系数矩阵 ======================
corr_matrix = df.corr(method='pearson')

# ====================== 绘制热力图（完整对称矩阵） ======================
plt.figure(figsize=(12, 10))  # 调整尺寸适应更多变量
try:
    sns.heatmap(
        corr_matrix,
        annot=True,  # 显示数值
        fmt=".2f",  # 数值保留2位小数
        cmap="coolwarm",  # 颜色映射（蓝-白-红）
        vmin=-1,  # 最小值（完全负相关）
        vmax=1,  # 最大值（完全正相关）
        linewidths=0.5,  # 格子线宽度
        square=True  # 强制格子为正方形（美观）
    )
    # 英文标题
    plt.title('Pearson Correlation Coefficient Matrix', fontsize=12)
    # 设置坐标轴标签为英文（如果列名是中文，需要先重命名）
    plt.xticks(rotation=45, ha='right')  # 旋转x轴标签避免重叠
    plt.yticks(rotation=0)  # y轴标签不旋转
    plt.tight_layout()  # 自动调整布局
    plt.show()
except Exception as e:
    print(f"热力图绘制失败: {str(e)}")

# ====================== 输出结果到新文件 ======================
try:
    # 提取相关系数矩阵（重置索引便于Excel存储）
    corr_df = corr_matrix.reset_index().rename(columns={'index': 'Variable'})

    # 写入新文件
    with pd.ExcelWriter(output_file_path, engine='openpyxl') as writer:
        corr_df.to_excel(
            writer,
            sheet_name='Correlation_Matrix',  # 英文工作表名
            index=False,  # 不保留原索引
            header=True
        )
    print(f"处理完成！结果已保存至新文件：{output_file_path}")
except PermissionError:
    print(f"权限错误：文件 {output_file_path} 可能被其他程序打开，请关闭后再试")
except Exception as e:
    print(f"写入新文件失败: {str(e)}")