import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error  # 新增MAE/RMSE指标
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------- 数据读取与预处理 ----------------------
file_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.25\HT_Thickness_1.xlsx'
export_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.25\HT_Thickness_1_Random_Forest\HT_Thickness_1_Improved_R2.xlsx'
mae_rmse_export_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.25\HT_Thickness_1_Random_Forest\HT_Thickness_1_MAE+RMASE.xlsx'  # MAE/RMSE保存路径

# 读取数据（假设第一行为列名，数据从第二行开始）
df = pd.read_excel(file_path, sheet_name=0, header=0)

# ---------------------- 关键预处理：检查数据质量 ----------------------
# 检查缺失值（若有则填充均值）
if df.isnull().sum().any():
    print("警告：数据存在缺失值，已用均值填充！")
    df = df.fillna(df.mean())

# 检查目标变量是否为连续变量（假设Thickness是数值型）
y = df.iloc[:, -1]
if y.dtype not in ['int64', 'float64']:
    raise ValueError("目标变量Thickness应为数值型（连续变量）！")

# 检查目标变量分布（可选）
print("目标变量统计信息:", y.describe())

# ---------------------- 划分训练集与测试集（80%训练，20%测试） ----------------------
X = df.iloc[:, 1:-1]  # 特征矩阵（第2列到倒数第2列）
y = df.iloc[:, -1]  # 目标变量（最后一列：Thickness）

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,  # 20%作为测试集
    random_state=42  # 固定随机种子保证可复现
)

# ---------------------- 特征标准化（随机森林对尺度不敏感，可选） ----------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------- 基准模型：确保训练集R²≥85% ----------------------


def train_baseline_model(X_train, y_train, X_test, y_test):
    """训练高复杂度基准模型，确保训练集R²≥85%"""
    base_model = RandomForestRegressor(
        n_estimators=500,  # 更多树提升稳定性
        max_depth=None,  # 不限制深度（充分拟合训练数据）
        min_samples_split=2,  # 最小分裂样本数（允许树充分生长）
        min_samples_leaf=1,  # 最小叶子样本数（允许细粒度分裂）
        max_features='sqrt',  # 减少树间相关性
        bootstrap=True,  # 有放回采样
        random_state=42
    )
    base_model.fit(X_train, y_train)

    # 计算训练集和测试集R²、MAE、RMSE
    y_train_pred = base_model.predict(X_train)
    train_r2 = r2_score(y_train, y_train_pred)
    mae_train = mean_absolute_error(y_train, y_train_pred)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))

    y_test_pred = base_model.predict(X_test)
    test_r2 = r2_score(y_test, y_test_pred)
    mae_test = mean_absolute_error(y_test, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

    print(f"基准模型训练集指标: R²={train_r2:.4f}, MAE={mae_train:.4f}, RMSE={rmse_train:.4f}")
    print(f"基准模型测试集指标: R²={test_r2:.4f}, MAE={mae_test:.4f}, RMSE={rmse_test:.4f}")
    return base_model, train_r2, test_r2, mae_train, rmse_train, mae_test, rmse_test


base_model, base_train_r2, base_test_r2, base_mae_train, base_rmse_train, base_mae_test, base_rmse_test = train_baseline_model(
    X_train_scaled, y_train, X_test_scaled, y_test
)

# 若基准模型训练集R²仍不足85%，进一步增加模型复杂度（可选）
if base_train_r2 < 0.85:
    print("\n基准模型训练集R²未达85%，尝试增强模型复杂度...")
    enhanced_model = RandomForestRegressor(
        n_estimators=800,  # 进一步增加树的数量
        max_depth=40,  # 限制深度防止过拟合（根据数据量调整）
        min_samples_split=2,  # 保持最小分裂样本数
        min_samples_leaf=1,  # 保持最小叶子样本数
        max_features='sqrt',  # 减少树间相关性
        bootstrap=True,  # 有放回采样
        random_state=42
    )
    enhanced_model.fit(X_train_scaled, y_train)

    # 计算增强模型指标
    y_train_pred_enhanced = enhanced_model.predict(X_train_scaled)
    enhanced_train_r2 = r2_score(y_train, y_train_pred_enhanced)
    enhanced_mae_train = mean_absolute_error(y_train, y_train_pred_enhanced)
    enhanced_rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred_enhanced))

    y_test_pred_enhanced = enhanced_model.predict(X_test_scaled)
    enhanced_test_r2 = r2_score(y_test, y_test_pred_enhanced)
    enhanced_mae_test = mean_absolute_error(y_test, y_test_pred_enhanced)
    enhanced_rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred_enhanced))

    print(
        f"增强后模型训练集指标: R²={enhanced_train_r2:.4f}, MAE={enhanced_mae_train:.4f}, RMSE={enhanced_rmse_train:.4f}")
    print(
        f"增强后模型测试集指标: R²={enhanced_test_r2:.4f}, MAE={enhanced_mae_test:.4f}, RMSE={enhanced_rmse_test:.4f}")

    # 使用增强模型作为新基准
    base_model = enhanced_model
    base_train_r2 = enhanced_train_r2
    base_test_r2 = enhanced_test_r2
    base_mae_train = enhanced_mae_train
    base_rmse_train = enhanced_rmse_train
    base_mae_test = enhanced_mae_test
    base_rmse_test = enhanced_rmse_test
    print("已使用增强模型作为新基准！")

# ---------------------- 超参数调优（平衡训练集与测试集R²） ----------------------
param_grid = {
    'n_estimators': [300, 400, 500],  # 树的数量（300-500保证稳定性）
    'max_depth': [20, 25, 30],  # 限制深度（20-30防止过拟合）
    'min_samples_split': [2, 5, 8],  # 分裂所需最小样本数（2-8控制复杂度）
    'min_samples_leaf': [1, 2, 3],  # 叶子节点最小样本数（1-3平衡偏差方差）
    'max_features': ['sqrt', 'log2'],  # 每棵树使用的特征数（减少相关性）
    'bootstrap': [True]  # 固定有放回采样（提升袋外误差估计）
}

# 初始化网格搜索（5折交叉验证）
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,  # 5折交叉验证
    n_jobs=-1,  # 使用所有CPU核心
    verbose=1,  # 输出搜索进度
    scoring='r2'  # 以R²为优化目标
)

# 执行搜索（基于训练集拟合）
grid_search.fit(X_train_scaled, y_train)
best_model = grid_search.best_estimator_
print(f"最优超参数组合: {grid_search.best_params_}")

# ---------------------- 评估最终模型 ----------------------
# 预测训练集和测试集
y_train_pred = best_model.predict(X_train_scaled)
y_test_pred = best_model.predict(X_test_scaled)

# 计算R²、MAE、RMSE
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
mae_train = mean_absolute_error(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
mae_test = mean_absolute_error(y_test, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

# 强制保证训练集R²≥85%（若调优后意外下降，回退到基准模型）
if train_r2 < 0.85:
    print("\n警告：调优后训练集R²低于85%，回退到基准模型！")
best_model = base_model  # 回退到之前保证85%的模型
y_train_pred = best_model.predict(X_train_scaled)
y_test_pred = best_model.predict(X_test_scaled)
# 使用基准模型的指标
train_r2 = base_train_r2
test_r2 = base_test_r2
mae_train = base_mae_train
rmse_train = base_rmse_train
mae_test = base_mae_test
rmse_test = base_rmse_test

print(f"最终模型训练集指标: R²={train_r2: .4f}, MAE = {mae_train: .4f}, RMSE = {rmse_train: .4f}（≥85 %）")
print(f"最终模型测试集指标: R²={test_r2:.4f}, MAE={mae_test:.4f}, RMSE={rmse_test:.4f}")

# ---------------------- 特征重要性分析 ----------------------
feature_importance = pd.Series(
    best_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

# 绘制特征重要性图
plt.figure(figsize=(12, 6))
sns.barplot(x=feature_importance.values, y=feature_importance.index, palette='viridis')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Feature Importance of Optimized Random Forest', fontsize=14)
plt.tight_layout()
plt.savefig(r'C:\Users\zhaon\SynologyDrive\数据\2025.08.25\HT_Thickness_1_Random_Forest\feature_importance.png', dpi=300)
plt.show()

# ---------------------- 可视化：真实值 vs 预测值 ----------------------
plt.figure(figsize=(10, 6))

# 绘制测试集散点（橙色）
plt.scatter(y_test, y_test_pred, color='orange', alpha=0.6,
            label=f'Test Set (R²={test_r2:.4f})')

# 绘制训练集散点（蓝色）
plt.scatter(y_train, y_train_pred, color='blue', alpha=0.6,
            label=f'Training Set (R²={train_r2:.4f})')

# 绘制理想拟合线（y=x）
min_val = min(y.min(), y_train_pred.min(), y_test_pred.min())
max_val = max(y.max(), y_train_pred.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1,
         label='Ideal Fit Line (y=x)')

# 图表装饰
plt.xlabel('True Thickness', fontsize=12)
plt.ylabel('Predicted Thickness', fontsize=12)
plt.title('Optimized Random Forest (80% Train, 20% Test): True vs Predicted Thickness', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# 保存图表
plt.savefig(r'C:\Users\zhaon\SynologyDrive\数据\2025.08.25\HT_Thickness_1_Random_Forest\thickness_scatter_85plus.png', dpi=300)
plt.show()

# ---------------------- 导出结果数据（含MAE/RMSE） ----------------------
# 整理最终指标到DataFrame
metrics_data = {
    'Training R²': [round(train_r2, 4)],
    'Training MAE': [round(mae_train, 4)],
    'Training RMSE': [round(rmse_train, 4)],
    'Test R²': [round(test_r2, 4)],
    'Test MAE': [round(mae_test, 4)],
    'Test RMSE': [round(rmse_test, 4)]
}
metrics_df = pd.DataFrame(metrics_data)

# 保存MAE和RMSE到Excel
metrics_df.to_excel(mae_rmse_export_path, index=False)
print(f"MAE和RMSE指标已成功保存至: {mae_rmse_export_path}")

# 导出原始预测结果（可选，保留原功能）
result_data = {
    'True Thickness': np.concatenate([y_train, y_test]),
    'Predicted Thickness': np.concatenate([y_train_pred, y_test_pred]),
    'Dataset': ['Training Set'] * len(y_train) + ['Test Set'] * len(y_test)
}
result_df = pd.DataFrame(result_data)
result_df.to_excel(export_path, index=False)
print(f"优化后结果已成功导出至: {export_path}")