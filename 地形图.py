#%%导入
import numpy as np
import mne
from mne.preprocessing import ICA
from mne.time_frequency import tfr_morlet
from mne import io
from mne.datasets import sample
import matplotlib
matplotlib.use('Qt5Agg') 
import matplotlib.pyplot as plt
from mne.viz import plot_topomap
plt.ion()
import h5py
import os
import glob
from scipy.signal import welch
from mne import create_info
from mne.viz import plot_topomap
from mne.minimum_norm import compute_source_psd, read_inverse_operator
from mne import baseline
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

#%%定义电极点信息

ch_names = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 
            'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 
            'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'FT9', 'FT10', 
            'TP9', 'TP10', 'F1', 'F2', 'C1', 'C2', 'P1', 'P2', 'AF3', 'AF4', 'FC3', 'FC4',
            'CP3', 'CP4', 'PO3', 'PO4', 'F5', 'F6', 'C5', 'C6', 'P5', 'P6', 'AF7', 'AF8',
            'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'Fpz', 'CPz', 'POz', 'Oz']  # 共63个通道

sfreq = 500  # 设置采样率
info = mne.create_info(ch_names, sfreq=sfreq, ch_types='eeg')
info.set_montage('standard_1020')

#%% 文件读取 
#初始化数据集的空集
ERP_block1 = np.zeros([26, 63, 300]) 
ERP_block2 = np.zeros([26, 63, 300]) 
ERP_block3 = np.zeros([26, 63, 300]) 
ERP_block4 = np.zeros([26, 63, 300]) 
ERP_block5 = np.zeros([26, 63, 300]) 
ERP_block6 = np.zeros([26, 63, 300]) 

trial = np.zeros([27,7])

# 文件路径（确保路径正确，使用 glob 读取所有 H5 文件）
filepath = 'E:\\shuju\\shiyan1\\chuli\\high'  # 修改为实际文件夹路径

# 遍历所有被试的数据
for sub in range(26):
    filename = filepath + '\\'  + str(sub + 1) + '.h5'
    with h5py.File(filename, 'r') as f:
        # 读取数据
        block1 = np.array(f['block1'])[:,:,250:550]
        block2 = np.array(f['block2'])[:,:,250:550]
        block3 = np.array(f['block3'])[:,:,250:550]
        block4 = np.array(f['block4'])[:,:,250:550]
        block5 = np.array(f['block5'])[:,:,250:550]
        block6 = np.array(f['block6'])[:,:,250:550]

        
        # 删除最后一个电极点
        block1 = np.delete(np.array(block1), [19], axis=1)
        block2 = np.delete(np.array(block2), [19], axis=1)
        block3 = np.delete(np.array(block3), [19], axis=1)
        block4 = np.delete(np.array(block4), [19], axis=1)
        block5 = np.delete(np.array(block5), [19], axis=1)        
        block6 = np.delete(np.array(block6), [19], axis=1)        

        f.close()

        # 计算平均
    ERP_block1[sub] = np.average(block1, axis=0)
    ERP_block2[sub] = np.average(block2, axis=0)
    ERP_block3[sub] = np.average(block3, axis=0)
    ERP_block4[sub] = np.average(block4, axis=0)
    ERP_block5[sub] = np.average(block5, axis=0)
    ERP_block6[sub] = np.average(block6, axis=0)

    trial[sub+1,1] = block1.shape[0]
    trial[sub+1,2] = block2.shape[0]
    trial[sub+1,3] = block3.shape[0]
    trial[sub+1,4] = block4.shape[0]
    trial[sub+1,5] = block5.shape[0]
    trial[sub+1,6] = block6.shape[0]


#%%

# 修改此处
block1_s = np.mean(ERP_block1, axis=0)
block2_s = np.mean(ERP_block2, axis=0)
block3_s = np.mean(ERP_block3, axis=0)
block4_s = np.mean(ERP_block4, axis=0)
block5_s = np.mean(ERP_block5, axis=0)
block6_s = np.mean(ERP_block6, axis=0)

# 创建 MNE Evoked 对象用于绘图
evoked_block1 = mne.EvokedArray(block1_s, info)
evoked_block2 = mne.EvokedArray(block2_s, info)
evoked_block3 = mne.EvokedArray(block3_s, info)
evoked_block4 = mne.EvokedArray(block4_s, info)
evoked_block5 = mne.EvokedArray(block5_s, info)
evoked_block6 = mne.EvokedArray(block6_s, info)

#%% 时间窗平均
# 定义时间窗（125ms 到 200ms）
start_time = 0.125  # 125ms
end_time = 0.2  # 200ms

# 获取该时间窗对应的时间索引
times_idx = np.where((evoked_block1.times >= start_time) & (evoked_block1.times <= end_time))[0]

# 对该时间窗的数据进行平均处理
avg_block1 = np.mean(evoked_block1.data[:, times_idx], axis=1)
avg_block2 = np.mean(evoked_block2.data[:, times_idx], axis=1)
avg_block3 = np.mean(evoked_block3.data[:, times_idx], axis=1)
avg_block4 = np.mean(evoked_block4.data[:, times_idx], axis=1)
avg_block5 = np.mean(evoked_block5.data[:, times_idx], axis=1)
avg_block6 = np.mean(evoked_block6.data[:, times_idx], axis=1)

# 创建新的 EvokedArray 对象，表示该时间段的平均值
evoked_avg_block1 = mne.EvokedArray(avg_block1[:, None], info)
evoked_avg_block2 = mne.EvokedArray(avg_block2[:, None], info)
evoked_avg_block3 = mne.EvokedArray(avg_block3[:, None], info)
evoked_avg_block4 = mne.EvokedArray(avg_block4[:, None], info)
evoked_avg_block5 = mne.EvokedArray(avg_block5[:, None], info)
evoked_avg_block6 = mne.EvokedArray(avg_block6[:, None], info)

#%%
#data = evoked_avg_block1.data[:, 0] * 1e6
#fig, ax = plt.subplots()
#im, _ = plot_topomap(data, evoked_avg_block1.info, axes=ax, show=False,vlim=(-4.0, 4.0),cmap='RdBu_r')
#plt.colorbar(im, ax=ax)
#plt.show()

# 转为 µV 单位
avg_blocks = [
    evoked_avg_block1.data[:, 0] * 1e6,
    evoked_avg_block2.data[:, 0] * 1e6,
    evoked_avg_block3.data[:, 0] * 1e6,
    evoked_avg_block4.data[:, 0] * 1e6,
    evoked_avg_block5.data[:, 0] * 1e6,
    evoked_avg_block6.data[:, 0] * 1e6
]

titles = ['Block1', 'Block2', 'Block3', 'Block4', 'Block5', 'Block6']

# 循环绘制每个 block
for i, (data, title) in enumerate(zip(avg_blocks, titles)):
    fig, ax = plt.subplots(figsize=(3, 3))
    im, _ = plot_topomap(
        data, info, axes=ax, show=False,
        vlim=(-4.0, 4.0), cmap='RdBu_r', contours=6
    )
    cbar = plt.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label('µV', rotation=0, fontsize=8, labelpad=8)
    #ax.set_title(f'{title}（125–200 ms）',fontsize=14)
    plt.savefig(f'block{i}_topomap.pdf', bbox_inches='tight')
    plt.show()

print(os.getcwd())

#%%
# 转为微伏单位
avg_blocks = [
    avg_block1 * 1e6,
    avg_block2 * 1e6,
    avg_block3 * 1e6,
    avg_block4 * 1e6,
    avg_block5 * 1e6,
    avg_block6 * 1e6
]

titles = ['Block1', 'Block2', 'Block3', 'Block4', 'Block5', 'Block6']

# 创建 2x3 子图布局
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
fig.suptitle('125–200 ms 平均电位地形图（单位：µV）', fontsize=10)

# 绘制每个 block 的地形图
for i, (data, ax, title) in enumerate(zip(avg_blocks, axes.ravel(), titles)):
    im, _ = plot_topomap(
        data, info, axes=ax, show=False,
        vlim=(-4.0, 4.0), cmap='RdBu_r', contours=6
    )
    ax.set_title(title, fontsize=8)

# 添加统一的 colorbar，并设置单位
cbar = fig.colorbar(im, ax=axes, orientation='vertical',
                    fraction=0.03, pad=0.05)
cbar.set_label('µV', rotation=0, fontsize=8, labelpad=10)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()