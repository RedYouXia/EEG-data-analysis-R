import os
import numpy as np
import h5py
import matplotlib
matplotlib.use('Qt5Agg') 
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
pd.set_option('display.max_columns', None)
import pingouin as pg
from matplotlib.gridspec import GridSpec
import pingouin as pg
import pandas as pd

# 1. 设置中文字体为宋体（SimSun），非中文部分用 Times New Roman
matplotlib.rcParams['font.sans-serif'] = ['SimSun']  # 中文用宋体
matplotlib.rcParams['font.family'] = 'sans-serif'    # 默认用无衬线字体（但SimSun是衬线字体，这里仅作后备）

# 2. 设置数学公式、数字、符号等用 Times New Roman
matplotlib.rcParams['mathtext.fontset'] = 'custom'  
matplotlib.rcParams['mathtext.rm'] = 'Times New Roman'      # 常规字体
matplotlib.rcParams['mathtext.it'] = 'Times New Roman:italic'  # 斜体
matplotlib.rcParams['mathtext.bf'] = 'Times New Roman:bold'    # 粗体

# 3. 设置全局字体大小为六号（≈7.5pt）
matplotlib.rcParams['font.size'] = 7.5  # 六号字大小

# 4. 解决负号显示问题
matplotlib.rcParams['axes.unicode_minus'] = False
#%% 全局参数配置
ch_names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
            'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 
            'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'FT9', 'FT10', 
            'TP9', 'TP10', 'F1', 'F2', 'C1', 'C2', 'P1', 'P2', 'AF3', 'AF4', 'FC3', 'FC4',
            'CP3', 'CP4', 'PO3', 'PO4', 'F5', 'F6', 'C5', 'C6', 'P5', 'P6', 'AF7', 'AF8',
            'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'Fpz', 'CPz', 'POz', 'Oz']  # 保持原始通道列表不变
sfreq = 500
remove_ch_idx = 19  # 需要删除的通道索引

# FFT参数
Fs = 500
L = 1000
NFFT = 1024
frequencies = np.fft.fftfreq(NFFT, 1/Fs)[:NFFT//2 + 1]

# 频段定义 (单位：Hz)
band_defs = {
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30)
}

# 合并电极配置
combined_indices = [
    ch_names.index('Cz'),
    #ch_names.index('C1'),
    #ch_names.index('C2')
]

#%% 核心函数定义
def compute_trial_fft(trial_data, NFFT, L, channel_indices):
    """计算合并电极的FFT功率谱"""
    combined_data = np.mean(trial_data[channel_indices, :], axis=0)
    fft_result = np.fft.fft(combined_data, n=NFFT) / L
    amplitude = 2 * np.abs(fft_result[:NFFT//2 + 1])
    amplitude[0] /= 2  # DC校正
    amplitude[-1] /= 2  # Nyquist校正
    return amplitude

def calculate_band_power(psd, freq_mask):
    """计算指定频段的平均功率"""
    return psd[freq_mask].mean()

def calculate_ratios(power_data):
    """计算功率比值"""
    ratios = {
        'beta/alpha': power_data['beta'] / power_data['alpha'],
        'theta/alpha': power_data['theta'] / power_data['alpha'],
        '(theta+alpha)/beta': (power_data['theta'] + power_data['alpha']) / power_data['beta']
    }
    return ratios

#%% 数据加载与处理
def process_group(filepath, n_subjects):
    """处理单个组的数据"""
    band_power = {band: { 'mid': [], 'last': []} for band in band_defs}
    
    for sub in range(n_subjects):
        # 使用 os.path.join 构造平台无关的文件路径
        filepath_sub = os.path.join(filepath, f"{sub+1}.h5")
        with h5py.File(filepath_sub, 'r') as f:
            mid = np.delete(f['middle'][:], remove_ch_idx, axis=1)
            last = np.delete(f['last'][:], remove_ch_idx, axis=1)

        for stage, data in zip(['mid', 'last'], [mid, last]):
            sub_power = {band: [] for band in band_defs}
            
            for trial in data:
                psd = compute_trial_fft(trial, NFFT, L, combined_indices)
                
                for band, (fmin, fmax) in band_defs.items():
                    mask = (frequencies >= fmin) & (frequencies <= fmax)
                    sub_power[band].append(calculate_band_power(psd, mask))
            
            for band in band_defs:
                band_power[band][stage].append(np.mean(sub_power[band]))
    
    return band_power

# 处理两组数据
high_power = process_group('E:\\shuju\\shiyan1\\jxt\\high', 26)
low_power = process_group('E:\\shuju\\shiyan1\\jxt\\low', 26)

#%% 计算功率比值
def process_ratios(power_data):
    """计算所有阶段的功率比值"""
    ratios = {
        stage: calculate_ratios({
            band: np.array(power_data[band][stage])
            for band in band_defs
        }) 
        for stage in [ 'mid', 'last']
    }
    return ratios

high_ratios = process_ratios(high_power)
low_ratios = process_ratios(low_power)

#%% 构建统计分析数据框
def build_dataframe(power_data, ratio_data, group_name):
    """构建包含所有频段和比值的数据框"""
    records = []
    for sub_idx in range(len(power_data['alpha']['mid'])):
        for stage in [ 'mid', 'last']:
            record = {
                'Subject': f"{group_name}_{sub_idx+1}",
                'Group': group_name,
                'Stage': stage.capitalize(),
            }
            
            # 添加原始频段功率
            for band in band_defs:
                record[band] = power_data[band][stage][sub_idx]
            
            # 添加比值
            for ratio in ratio_data[stage]:
                record[ratio] = ratio_data[stage][ratio][sub_idx]
            
            records.append(record)
    return pd.DataFrame(records)

df_high = build_dataframe(high_power, high_ratios, 'High')
df_low = build_dataframe(low_power, low_ratios, 'Low')
df = pd.concat([df_high, df_low], ignore_index=True)

#%% 执行混合设计方差分析
def run_mixed_anova(df, dv):
    """执行混合设计方差分析"""
    return pg.mixed_anova(
        data=df,
        dv=dv,
        within='Stage',
        between='Group',
        subject='Subject'
    )

# 为避免重复，明确指定要分析的6个指标
metrics = ['theta', 'alpha', 'beta', 'beta/alpha', 'theta/alpha', '(theta+alpha)/beta']

results = {}
for metric in metrics:
    results[metric] = run_mixed_anova(df, metric)

# 打印结果
for metric, result in results.items():
    print(f"\n=== {metric.upper()} ===")
    print(result)


#%% 可视化分析结果
plt.figure(figsize=(18, 12))
gs = GridSpec(3, 3)

titles = [
    'Theta Power (4-8 Hz)', 'Alpha Power (8-12 Hz)', 'Beta Power (13-30 Hz)',
    'Beta/Alpha Ratio', 'Theta/Alpha Ratio', '(Theta+Alpha)/Beta Ratio'
]
colors = ['#1f77b4', '#ff7f0e']

for idx, metric in enumerate(metrics):
    ax = plt.subplot(gs[idx//3, idx%3])
    
    # 计算均值和标准误
    high_mean = df[df.Group=='High'].groupby('Stage')[metric].mean()
    high_sem = df[df.Group=='High'].groupby('Stage')[metric].sem()
    low_mean = df[df.Group=='Low'].groupby('Stage')[metric].mean()
    low_sem = df[df.Group=='Low'].groupby('Stage')[metric].sem()
    
    # 绘制折线图
    stages = ['Middle', 'Last']
    x = np.arange(len(stages))
    
    ax.errorbar(x-0.1, high_mean, yerr=high_sem, fmt='o-', 
                color=colors[0], capsize=5, label='High')
    ax.errorbar(x+0.1, low_mean, yerr=low_sem, fmt='s--',
                color=colors[1], capsize=5, label='Low')
    
    # 查找交互效应的 p 值（搜索标签中同时包含 'Group' 和 'Stage' 的项）
    result_df = results[metric].set_index('Source')
    interaction_keys = [key for key in result_df.index if 'Group' in key and 'Stage' in key]
    if interaction_keys:
        p_value_interaction = result_df.loc[interaction_keys[0], 'p-unc']
        if p_value_interaction < 0.05:
            ax.text(1, max(high_mean.max(), low_mean.max())*1.1, 
                    '*', ha='center', va='bottom', fontsize=20)
    
    ax.set_title(titles[idx], fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.grid(True, alpha=0.3)
    if idx == 0:
        ax.legend()
    if idx in [0, 3]:
        ax.set_ylabel('Normalized Power/Ratio')

plt.tight_layout()
plt.savefig('All_Metrics_Comparison.png', dpi=300)
plt.show()


#%% 事后检验与简单主效应分析
posthoc_results = {}

for metric, result in results.items():  # 遍历所有指标
    print(f"\n=== {metric.upper()} ===")
    print(result)

    # 提取 p 值信息
    p_values = result.set_index('Source')['p-unc']

    # **Stage 主效应显著** → 进行事后配对 t 检验
    if 'Stage' in p_values and p_values['Stage'] < 0.05:
        print(f"\n[事后检验] Stage 主效应显著 ({metric})，进行配对 t 检验")
        posthoc_results[f"{metric}_stage"] = pg.pairwise_tests(
            data=df, dv=metric, within='Stage', subject='Subject', 
            effsize='hedges', padjust='bonf'
        )
        print(posthoc_results[f"{metric}_stage"])

    # **Group 主效应显著** → 进行独立样本 t 检验
    if 'Group' in p_values and p_values['Group'] < 0.05:
        print(f"\n[事后检验] Group 主效应显著 ({metric})，进行独立样本 t 检验")
        posthoc_results[f"{metric}_group"] = pg.ttest(
            df[df.Group == 'High'][metric],
            df[df.Group == 'Low'][metric],
            correction=True
        )
        print(posthoc_results[f"{metric}_group"])

    # **交互作用（Group × Stage）显著** → 进行简单主效应分析
    interaction_keys = [key for key in p_values.index if 'Group' in key and 'Stage' in key]
    if any(p_values[key] < 0.05 for key in interaction_keys):
        print(f"\n[简单主效应分析] 交互作用显著 ({metric})，进行简单主效应分析")

        # (1) 在每个时间点上比较 High 和 Low 组
        for stage in ['Mid', 'Last']:
            print(f"\n> {stage} 时刻的高低组对比")
            posthoc_results[f"{metric}_group_{stage}"] = pg.ttest(
                df[(df.Stage == stage) & (df.Group == 'High')][metric],
                df[(df.Stage == stage) & (df.Group == 'Low')][metric],
                correction=True
            )
            print(posthoc_results[f"{metric}_group_{stage}"])

        # (2) 在每个组内部比较不同 Stage
        for group in ['High', 'Low']:
            print(f"\n> {group} 组内不同时间点的对比")
            posthoc_results[f"{metric}_stage_{group}"] = pg.pairwise_ttests(
                data=df[df.Group == group], dv=metric, within='Stage', subject='Subject', 
                effsize='cohen_d', padjust='bonf'
            )
            print(posthoc_results[f"{metric}_stage_{group}"])




#%% 组间差异箱线图
plt.figure(figsize=(15, 10))

for idx, metric in enumerate(metrics, 1):
    plt.subplot(2, 3, idx)
    
    # 执行独立样本t检验
    t, p = stats.ttest_ind(
        df[df.Group=='High'][metric],
        df[df.Group=='Low'][metric]
    )
    
    # 绘制箱线图
    bp = plt.boxplot(
        [df[df.Group=='High'][metric], df[df.Group=='Low'][metric]],
        patch_artist=True,
        labels=['High', 'Low'],
        widths=0.6
    )
    
    # 美化箱线
    for box, color in zip(bp['boxes'], colors):
        box.set_facecolor(color)
        box.set_alpha(0.6)
    
    # 添加标题，并显示t值和p值
    plt.title(f"{titles[idx-1]}\n(t={t:.2f}, p={p:.3f})", fontsize=10)
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Between_Group_Comparisons.png', dpi=300)
plt.show()

#%%
def compute_group_spectrum(filepath, n_subjects):
    """
    对于给定组数据，计算每个阶段（pre, mid, last）的平均频谱及标准误差。
    返回一个字典，键为阶段，值为元组 (mean_spectrum, sem_spectrum)。
    """
    group_spectra = {'mid': [], 'last': []}
    for sub in range(n_subjects):
        filepath_sub = os.path.join(filepath, f"{sub+1}.h5")
        with h5py.File(filepath_sub, 'r') as f:
            #pre = np.delete(f['pre'][:], remove_ch_idx, axis=1)
            mid = np.delete(f['middle'][:], remove_ch_idx, axis=1)
            last = np.delete(f['last'][:], remove_ch_idx, axis=1)
        
        for stage, data in zip(['mid', 'last'], [ mid, last]):
            trial_spectra = []
            for trial in data:
                spectrum = compute_trial_fft(trial, NFFT, L, combined_indices)
                trial_spectra.append(spectrum)
            trial_spectra = np.array(trial_spectra)
            subject_spectrum = trial_spectra.mean(axis=0)
            group_spectra[stage].append(subject_spectrum)
    
    group_result = {}
    for stage in group_spectra:
        subject_spectra = np.array(group_spectra[stage])
        mean_spectrum = subject_spectra.mean(axis=0)
        sem_spectrum = subject_spectra.std(axis=0) / np.sqrt(subject_spectra.shape[0])
        group_result[stage] = (mean_spectrum, sem_spectrum)
    return group_result

# 计算高低两组的频谱（路径和受试者数与之前保持一致）
group_spectrum_high = compute_group_spectrum('E:\\shuju\\shiyan1\\jxt\\high', 26)
group_spectrum_low  = compute_group_spectrum('E:\\shuju\\shiyan1\\jxt\\low', 26)

# 限制绘图频率范围：只绘制 0 到 35 Hz 部分
freq_limit = (frequencies >= 0) & (frequencies <= 35)

plt.figure(figsize=(18, 5))
stages = ['mid', 'last']
for i, stage in enumerate(stages):
    plt.subplot(1, 3, i+1)
    mean_high, sem_high = group_spectrum_high[stage]
    mean_low, sem_low   = group_spectrum_low[stage]
    
    # 转换单位为 μV（原始单位假定为伏特）
    mean_high_uv = mean_high * 1e6
    sem_high_uv = sem_high * 1e6
    mean_low_uv  = mean_low * 1e6
    sem_low_uv   = sem_low * 1e6

    plt.plot(frequencies[freq_limit], mean_high_uv[freq_limit], label='阈下高抑郁', color=colors[0])
    plt.fill_between(frequencies[freq_limit],
                     mean_high_uv[freq_limit] - sem_high_uv[freq_limit],
                     mean_high_uv[freq_limit] + sem_high_uv[freq_limit],
                     alpha=0.3, color=colors[0])
    plt.plot(frequencies[freq_limit], mean_low_uv[freq_limit], label='阈下低抑郁', color=colors[1])
    plt.fill_between(frequencies[freq_limit],
                     mean_low_uv[freq_limit] - sem_low_uv[freq_limit],
                     mean_low_uv[freq_limit] + sem_low_uv[freq_limit],
                     alpha=0.3, color=colors[1])
    
    plt.title(f'{stage.capitalize()} ', fontsize=7.5)
    plt.xlabel('频率 (Hz)', fontsize=7.5)
    plt.ylabel('振幅 (μV)', fontsize=7.5)
    plt.xlim(0, 35)
    
    # 固定设置 y 轴范围为 0 到 6 μV
    plt.ylim(0, 4)
    
    plt.legend()
    plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('Group_Spectrum_Comparison_muV.png', dpi=1000)
plt.show()

#%%
plt.figure(figsize=(12, 6))
gs = GridSpec(1, 2)  # 1行2列

# 只绘制这两个指标
metrics = ['beta/alpha', '(theta+alpha)/beta']
titles = ['Beta/Alpha Ratio', '(Theta+Alpha)/Beta Ratio']
colors = ['#1f77b4', '#ff7f0e']

for idx, metric in enumerate(metrics):
    ax = plt.subplot(gs[0, idx])  # 1行2列

    # 计算均值和标准误
    high_mean = df[df.Group == 'High'].groupby('Stage')[metric].mean()
    high_sem = df[df.Group == 'High'].groupby('Stage')[metric].sem()
    low_mean = df[df.Group == 'Low'].groupby('Stage')[metric].mean()
    low_sem = df[df.Group == 'Low'].groupby('Stage')[metric].sem()

    # 绘制折线图
    stages = ['中静息态', '后静息态']
    x = np.arange(len(stages))

    ax.errorbar(x - 0.1, high_mean, yerr=high_sem, fmt='o-', 
                color=colors[0], capsize=5, label='阈下高抑郁')
    ax.errorbar(x + 0.1, low_mean, yerr=low_sem, fmt='s--',
                color=colors[1], capsize=5, label='阈下低抑郁')

    # 查找交互效应的 p 值
    result_df = results[metric].set_index('Source')
    interaction_keys = [key for key in result_df.index if 'Group' in key and 'Stage' in key]
    if interaction_keys:
        p_value_interaction = result_df.loc[interaction_keys[0], 'p-unc']
        if p_value_interaction < 0.05:
            ax.text(1, max(high_mean.max(), low_mean.max()) * 1.1, 
                    '*', ha='center', va='bottom', fontsize=20)

    ax.set_title(titles[idx], fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.grid(True, alpha=0.3)
    
    if idx == 0:
        ax.set_ylabel('比率',fontsize=7.5)
    if idx == 1:
        ax.legend()

plt.tight_layout()
plt.savefig('Selected_Metrics_Comparison.png', dpi=1000)
plt.show()
