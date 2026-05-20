import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import shap

# ---------------------- 配置参数 ----------------------
input_file = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\RDKit_1+2+3_Selected.xlsx'  # 输入文件路径
output_file = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.30\RDKit_Features_SHAP+RF_Importance_Selected.xlsx'  # 输出Excel路径（双Sheet）
shap_plot_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.30\SHAP_summary_plot_Selected.png'  # SHAP摘要图路径
rf_importance_plot_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.30\RF_Importance_plot_Selected.png'  # RF重要性图路径
random_seed = 42  # 随机种子（保证结果可复现）

# ---------------------- 数据加载与验证 ----------------------
try:
    # 读取Excel数据（第一行为列名）
    data = pd.read_excel(input_file, header=0)

    # 打印数据概览（调试用）
    print("=" * 60)
    print(f"成功读取文件，数据形状：{data.shape}（行数, 列数）")
    print("数据列名：", data.columns.tolist())
    print("数据前5行示例：")
    print(data.head())
    print("=" * 60)

    # 检查列数是否满足最低要求（至少3列）
    if data.shape[1] < 3:
        raise ValueError(f"数据仅有{data.shape[1]}列，需要至少3列（格式要求：[样本标识, 特征1, ..., 特征N, Thickness]）")

    # 自动识别列角色（灵活适配不同数据结构）
    sample_id_col = 0  # 样本标识列索引（第1列）
    target_col = -1  # 目标变量列索引（最后一列）
    feature_cols = slice(1, target_col)  # 特征列范围：第2列到倒数第2列

    # 提取各部分数据
    sample_id = data.iloc[:, sample_id_col].astype(str)  # 样本标识转为字符串
    features = data.iloc[:, feature_cols].select_dtypes(include=np.number)  # 仅保留数值型特征
    target = data.iloc[:, target_col]

    # 检查特征是否非空
    if features.empty:
        raise ValueError("未检测到有效的数值型特征列（请确保中间列包含数值型RDKit特征）")

    # 检查目标变量是否为数值型
    if not pd.api.types.is_numeric_dtype(target):
        raise ValueError("目标变量（Thickness）必须为数值型")

except Exception as e:
    raise RuntimeError(f"数据加载或验证失败：{e}") from e

# ---------------------- 缺失值处理 ----------------------
# 填充特征缺失值（仅数值列）
features = features.fillna(features.mean(numeric_only=True))

# 填充目标变量缺失值（用均值）
target = target.fillna(target.mean())

# ---------------------- 随机森林模型训练 ----------------------
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=random_seed,
    n_jobs=-1
)
rf_model.fit(features, target)

# ---------------------- SHAP值计算 ----------------------
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(features)  # 计算SHAP值

# ---------------------- 提取基线值（修复数组格式化问题） ----------------------
baseline = explainer.expected_value
if isinstance(baseline, np.ndarray):
    baseline = baseline[0]  # 若为数组（如多输出模型），取第一个元素

# ---------------------- 1. SHAP摘要图绘制（保留负值，X轴显示全范围） ----------------------
plt.rcParams['font.sans-serif'] = ['Arial']  # 英文显示
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 创建画布
plt.figure(figsize=(15, 9))

# 绘制SHAP摘要图（红蓝配色，X轴自动显示全范围）
shap.summary_plot(
    shap_values,
    features,
    feature_names=features.columns.tolist(),
    plot_type="dot",
    color="coolwarm",  # 红蓝配色（红：正影响，蓝：负影响）
    alpha=0.6,  # 点透明度
    show=False  # 不立即显示（用于保存）
)

# 获取当前坐标轴并调整X轴范围（自动显示负到正）
ax = plt.gca()
x_min, x_max = ax.get_xlim()  # 获取当前X轴范围
ax.set_xlim(min(x_min, 0), max(x_max, 0))  # 确保包含0点和所有正负值

# 添加英文标题和标签
plt.title(
    f"SHAP Feature Importance",
    fontsize=18,
    pad=20
)
plt.xlabel("SHAP Value", fontsize=16)
plt.ylabel("Features", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# 调整布局并保存
plt.tight_layout()
plt.savefig(shap_plot_path, dpi=300, bbox_inches='tight')
plt.close()

# ---------------------- 2. 随机森林特征重要性计算与绘图（Y轴从上到下递增） ----------------------
# 获取特征重要性得分（模型内置属性）
rf_importance = rf_model.feature_importances_

# 创建特征重要性DataFrame并按重要性降序排序（最高在前）
rf_importance_df = pd.DataFrame({
    "Feature": features.columns,
    "Importance": rf_importance
}).sort_values(by="Importance", ascending=False)  # 降序排列（最高在前）

# 绘制水平条形图（红蓝配色，Y轴从上到下递增）
plt.figure(figsize=(10, 6))
bars = plt.barh(
    y=rf_importance_df["Feature"],  # 特征名称（Y轴顺序由DataFrame顺序决定）
    width=rf_importance_df["Importance"],  # 重要性得分
    color=plt.cm.coolwarm(np.linspace(0, 1, len(rf_importance_df))),  # 红蓝渐变配色（与SHAP一致）
    edgecolor="black"  # 条形边缘黑色
)

# 反转Y轴顺序（使最高的特征在最上面）
plt.gca().invert_yaxis()

# 添加数值标签（右侧显示具体重要性值）
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 0.01,  # 标签位置（宽度+偏移量）
        bar.get_y() + bar.get_height() / 2,  # 垂直居中
        f"{width:.4f}",
        va="center",  # 垂直居中对齐
        ha="left",  # 左侧对齐
        fontsize=14,
        color="black"  # 标签颜色
    )

# 设置图表标题和标签
plt.title("Random Forest Feature Importance", fontsize=20, pad=20)
plt.xlabel("Importance Score", fontsize=18)
plt.ylabel("Features", fontsize=18)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.xlim(0, max(rf_importance_df["Importance"]) * 1.1)  # 调整X轴范围留出标签空间
plt.tight_layout()

# 保存图表
plt.savefig(rf_importance_plot_path, dpi=300, bbox_inches='tight')
plt.close()

# ---------------------- 结果导出（双Sheet到Excel） ----------------------
# 创建SHAP结果DataFrame
shap_df = pd.DataFrame(
    shap_values,
    columns=[f"SHAP_{col}" for col in features.columns]
)

# 合并原始数据和SHAP结果（第一个Sheet）
with pd.ExcelWriter(output_file, engine='openpyxl', mode='w') as writer:
    # 写入原始数据+SHAP值（Sheet1）
    final_results = pd.concat([
        sample_id.reset_index(drop=True),
        features.reset_index(drop=True),
        target.reset_index(drop=True).rename("Thickness"),
        shap_df.reset_index(drop=True)
    ], axis=1)
    final_results.to_excel(writer, sheet_name="SHAP_Results", index=False)

    # 写入RF重要性数据（Sheet2）
    rf_importance_df.to_excel(writer, sheet_name="RF_Importance", index=False)

print("===== 分析完成 =====")
print(f"SHAP摘要图已保存至：{shap_plot_path}")
print(f"RF重要性图已保存至：{rf_importance_plot_path}")
print(f"双Sheet结果已保存至：{output_file}")
print(f"随机森林基线值（Mean Thickness Prediction）：{baseline:.4f}")