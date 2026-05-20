import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
from matplotlib.font_manager import FontProperties

# ---------------------- 配置参数 ----------------------
input_file = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\HT_Thickness_3.xlsx'
output_file = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\Round_4\HT_Thickness_3_Predict_3_5nm.xlsx'
feature_plot_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\Round_4\HT_Thickness_3_Predict_points_3_5nm.png'
thickness_hist_path = r'C:\Users\zhaon\SynologyDrive\数据\2025.08.29\Round_4\Thickness_Distribution_3_3_5nm.png'
n_samples = 20000  # 生成的特征样本数量
target_range = (3, 5)  # 目标Thickness范围（3~5nm）
random_state = 42  # 随机种子
predict_hist_bins = 50  # 预测值直方图分箱数
font_path = r'C:\Windows\Fonts\Arial.ttf'  # 英文字体路径（替换为系统支持的英文字体）
font_prop = FontProperties(fname=font_path, size=12)  # 设置英文字体

# ---------------------- 步骤1：读取数据并预处理（修复π值概率计算） ----------------------
try:
    # 检查文件存在性
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    df = pd.read_excel(input_file, header=0)

    # 数据基本检查
    if df.empty:
        raise ValueError("Input data is empty. Please check the file content.")
    if len(df.columns) < 2:
        raise ValueError("Input data has insufficient columns. Need at least 1 feature + 1 target.")

    # 提取特征和目标列
    feature_names = df.columns[1:-1].tolist()
    target_name = df.columns[-1]

    if not feature_names:
        raise ValueError(
            "No feature columns detected. Check data column structure (features should be middle columns, target last).")
    if not pd.api.types.is_numeric_dtype(df[target_name]):
        raise TypeError(f"Target column '{target_name}' is not numeric.")

    # 关键修复1：过滤训练数据中B/X超出1~11的样本
    initial_rows = len(df)
    df = df[(df['B'] >= 1) & (df['B'] <= 11) & (df['X'] >= 1) & (df['X'] <= 11)]
    filtered_rows = initial_rows - len(df)
    if filtered_rows > 0:
        print(f"Warning: {filtered_rows} rows with B/X out of 1~11 range removed from training data.")

    # 关键修复2：处理π值为0或1（确保仅保留有效值并重新计算概率）
    # 过滤非0/1的异常值
    valid_pi_mask = df['π'].isin([0, 1])
    df = df[valid_pi_mask]
    filtered_pi_rows = initial_rows - len(df)
    if filtered_pi_rows > 0:
        print(f"Warning: {filtered_pi_rows} rows with invalid π values (non-0/1) removed from training data.")

    # 重新计算π的0/1概率（确保和为1）
    pi_counts = df['π'].value_counts(normalize=True)
    prob_0 = pi_counts.get(0, 0.0)  # 若没有0，默认概率0
    prob_1 = pi_counts.get(1, 0.0)  # 若没有1，默认概率0
    # 强制概率和为1（避免浮点误差）
    total_prob = prob_0 + prob_1
    if total_prob > 0:
        prob_0 /= total_prob  # 归一化
        prob_1 /= total_prob
    else:
        # 若训练数据中无有效π值（全被过滤），默认各0.5
        prob_0, prob_1 = 0.5, 0.5

    # 生成π值（严格0或1，概率和为1）
    df['π'] = np.random.choice([0, 1], size=len(df), p=[prob_0, prob_1])

    # 训练数据Thickness分布分析（单位：nm）
    thickness_stats = {
        'Train_Min (nm)': df[target_name].min(),
        'Train_25% (nm)': df[target_name].quantile(0.25),
        'Train_Mean (nm)': df[target_name].mean(),
        'Train_50% (nm)': df[target_name].median(),
        'Train_75% (nm)': df[target_name].quantile(0.75),
        'Train_Max (nm)': df[target_name].max()
    }
    print("\n===== Training Data Thickness Distribution (Filtered, nm) =====")
    for k, v in thickness_stats.items():
        print(f"{k}: {v:.4f}")

    # 检查训练数据中目标范围内的样本数量（3~5nm）
    train_in_range = df[(df[target_name] >= target_range[0]) & (df[target_name] <= target_range[1])]
    print(f"\nNumber of training samples with Thickness in {target_range} nm: {len(train_in_range)}")

    # 处理缺失值
    initial_rows = len(df)
    df = df.dropna()
    if len(df) < initial_rows:
        print(f"Warning: {initial_rows - len(df)} rows with missing values removed from training data.")

except Exception as e:
    raise RuntimeError(f"Step 1 (Data Loading & Preprocessing) failed: {e}")

# ---------------------- 步骤2：训练随机森林模型 ----------------------
try:
    X = df[feature_names]
    y = df[target_name]

    if X.isnull().any().any():
        raise ValueError("Feature data still contains missing values. Check preprocessing steps.")

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
        verbose=1
    )
    model.fit(X, y)
    print("\nModel training completed.")

    # 模型性能评估
    train_score = model.score(X, y)
    print(f"Training set R² score: {train_score:.4f}")

except Exception as e:
    raise RuntimeError(f"Step 2 (Model Training) failed: {e}")

# ---------------------- 步骤3：生成特征样本并预测（单位：nm） ----------------------
try:
    samples = pd.DataFrame(columns=feature_names)

    # 严格限制特征范围（B/X=1~11，π=0/1，其他特征基于训练数据分布）
    for feature in feature_names:
        if feature == 'B':
            samples[feature] = np.random.uniform(1, 11, n_samples)
        elif feature == 'X':
            samples[feature] = np.random.uniform(1, 11, n_samples)
        elif feature == 'π':
            # 使用归一化后的概率生成0/1
            samples[feature] = np.random.choice([0, 1], size=n_samples, p=[prob_0, prob_1])
        else:
            data_min = X[feature].min()
            data_max = X[feature].max()
            data_mean = X[feature].mean()
            data_std = X[feature].std()
            lower = max(data_min - 3 * data_std, data_min * 0.8)
            upper = min(data_max + 3 * data_std, data_max * 1.2)
            samples[feature] = np.random.uniform(lower, upper, n_samples)

    # 生成预测值并分析分布（单位：nm）
    pred_thickness = model.predict(samples)
    print("\n===== Predicted Value Statistics (nm) =====")
    print(f"Total samples: {len(pred_thickness)}")
    print(f"Minimum: {np.min(pred_thickness):.4f} nm")
    print(f"Maximum: {np.max(pred_thickness):.4f} nm")
    print(f"Mean: {np.mean(pred_thickness):.4f} nm")
    print(f"Standard Deviation: {np.std(pred_thickness):.4f} nm")

    # 绘制预测值分布直方图（英文标签，单位nm）
    plt.figure(figsize=(10, 6))
    sns.histplot(df[target_name], bins=predict_hist_bins, kde=True, color='lightcoral',
                 label='Training Data (≤1000 nm)')
    sns.histplot(pred_thickness, bins=predict_hist_bins, kde=True, color='skyblue', label='Predicted Samples')
    plt.axvline(target_range[0], color='green', linestyle='--', linewidth=2,
                label=f'Target Lower Bound ({target_range[0]} nm)')
    plt.axvline(target_range[1], color='green', linestyle='--', linewidth=2,
                label=f'Target Upper Bound ({target_range[1]} nm)')
    plt.title('Thickness Distribution Comparison (Training Data vs Predicted Samples, nm)', fontproperties=font_prop)
    plt.xlabel('Thickness (nm)', fontproperties=font_prop)
    plt.ylabel('Sample Count', fontproperties=font_prop)
    plt.legend(prop=font_prop)
    plt.savefig(thickness_hist_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nPredicted value histogram saved to: {thickness_hist_path}")

except Exception as e:
    raise RuntimeError(f"Step 3 (Sample Generation & Prediction) failed: {e}")

# ---------------------- 步骤4：筛选目标范围内的样本（3~5nm） ----------------------
try:
    mask = (pred_thickness >= target_range[0]) & (pred_thickness <= target_range[1])
    filtered_samples = samples[mask].copy()

    print(f"\nNumber of samples with Thickness in {target_range} nm: {len(filtered_samples)}")

    # 深度调试信息（无符合样本时）
    if len(filtered_samples) == 0:
        print("\n===== Debug Information (No Matching Samples) =====")
        print(f"Target range: {target_range} nm")
        print(
            f"Minimum predicted value: {np.min(pred_thickness):.4f} nm (Training data minimum: {thickness_stats['Train_Min (nm)']:.4f} nm)")
        print(
            f"Maximum predicted value: {np.max(pred_thickness):.4f} nm (Training data maximum: {thickness_stats['Train_Max (nm)']:.4f} nm)")
        print("\nPossible reasons and suggestions:")
        print("1. Model prediction shift: Training data may have no samples in the target range (3~5 nm).")
        print(f"   → Check number of training samples in {target_range}: {len(train_in_range)}")
        print("2. Feature generation range too narrow: Generated features cannot cover target conditions.")
        print("   → Try expanding feature generation range (current: B/X=1~11, others=±3σ)")
        print("3. Model limitation: Model fails to learn patterns for low Thickness (3~5 nm).")
        print("   → Check feature correlations with Thickness.")
        print("4. Target range unreasonable: Range may exceed model capabilities.")

        corr = df[feature_names + [target_name]].corr()[target_name].drop(target_name)
        print("\nFeature correlations with Thickness:")
        print(corr.to_string())

        raise ValueError(f"No samples found in the target Thickness range ({target_range} nm).")

except Exception as e:
    raise RuntimeError(f"Step 4 (Sample Filtering) failed: {e}")

# ---------------------- 步骤5：输出统计结果到Excel ----------------------
try:
    stats = {
        'Feature': feature_names,
        'Min (nm)': [filtered_samples[f].min() for f in feature_names],
        '25% (nm)': [filtered_samples[f].quantile(0.25) for f in feature_names],
        '50% (nm)': [filtered_samples[f].quantile(0.50) for f in feature_names],
        '75% (nm)': [filtered_samples[f].quantile(0.75) for f in feature_names],
        'Max (nm)': [filtered_samples[f].max() for f in feature_names]
    }
    stats_df = pd.DataFrame(stats)

    with pd.ExcelWriter(output_file, engine='openpyxl', mode='w') as writer:
        stats_df.to_excel(writer, sheet_name='Feature_Ranges', index=False)
        filtered_samples.to_excel(writer, sheet_name='Plot_Data', index=False)

    print(f"\nStatistical results and plot data saved to: {output_file}")

except Exception as e:
    raise RuntimeError(f"Step 5 (Result Export) failed: {e}")

# ---------------------- 步骤6：绘制多特征点状图（英文标签，单位nm） ----------------------
try:
    n_features = len(feature_names)
    ncols = min(n_features, 3)
    nrows = (n_features + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols * 5, nrows * 3.5))
    axes = axes.flatten()

    for i, feature in enumerate(feature_names):
        sample_size = min(200, len(filtered_samples))
        sample_idx = np.random.choice(len(filtered_samples), size=sample_size, replace=False)
        y_vals = filtered_samples.iloc[sample_idx][feature]

        axes[i].scatter(
            x=np.arange(sample_size),
            y=y_vals,
            alpha=0.7,
            s=25,
            color='steelblue',
            edgecolor='white',
            linewidth=0.5
        )

        axes[i].set_title(f'{feature}\n(Thickness: {target_range[0]:.2f}~{target_range[1]:.2f} nm)',
                          fontsize=12, pad=15, fontproperties=font_prop)
        axes[i].set_xlabel('Random Sample Index', fontproperties=font_prop)
        axes[i].set_ylabel(feature, fontproperties=font_prop)
        axes[i].grid(True, linestyle='--', alpha=0.3)

        y_min, y_max = axes[i].get_ylim()
        y_range = y_max - y_min
        axes[i].set_ylim([y_min - 0.05 * y_range, y_max + 0.05 * y_range])

    # 隐藏多余子图
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(feature_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nFeature distribution plot saved to: {feature_plot_path}")

except Exception as e:
    raise RuntimeError(f"Step 6 (Plotting) failed: {e}")

print("\nAll tasks completed successfully!")