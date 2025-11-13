#%%导入
import mne
from mne import baseline
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp, ttest_ind, ttest_rel, f_oneway
from mne.stats import fdr_correction, f_mway_rm
import h5py
import numpy as np
import pandas as pd
import os
from mne.time_frequency import tfr_array_morlet
from neurora.stuff import clusterbased_permutation_1d_1samp_1sided, \
 permutation_test, \
 clusterbased_permutation_2d_1samp_2sided, \
 clusterbased_permutation_2d_2sided

#%%读取高组
filepath_high = 'E:\\shuju\\shiyan1\\chuli\\high'
tfr_block1_high = np.zeros([26, 63, 13, 750])
tfr_block2_high = np.zeros([26, 63, 13, 750])
tfr_block3_high = np.zeros([26, 63, 13, 750])
tfr_block4_high = np.zeros([26, 63, 13, 750])
tfr_block5_high = np.zeros([26, 63, 13, 750])
tfr_block6_high = np.zeros([26, 63, 13, 750])
tfr_high = np.zeros([27,7])

for sub_high in range(26):
    filename = filepath_high + '\\' + str(sub_high + 1) + '.h5'
    with h5py.File(filename, 'r') as f:
        #right_high = np.array(f['right'])
        #congruent_high = np.array(f['congruent'])
        #incongruent_high = np.array(f['incongruent'])
        block1_high = np.array(f['block1'])[:,:,0:750]
        block2_high = np.array(f['block2'])[:,:,0:750]
        block3_high = np.array(f['block3'])[:,:,0:750]
        block4_high = np.array(f['block4'])[:,:,0:750]
        block5_high = np.array(f['block5'])[:,:,0:750]
        block6_high = np.array(f['block6'])[:,:,0:750]
        block1_high = np.delete(np.array(block1_high), [19], axis=1)
        block2_high = np.delete(np.array(block2_high), [19], axis=1)
        block3_high = np.delete(np.array(block3_high), [19], axis=1)
        block4_high = np.delete(np.array(block4_high), [19], axis=1)
        block5_high = np.delete(np.array(block5_high), [19], axis=1)
        block6_high = np.delete(np.array(block6_high), [19], axis=1)
        f.close() 
        
    freqs = np.arange(4,30,2)
    n_cycles = freqs / 2
    subtfr_h1 = tfr_array_morlet(block1_high, 500, freqs, n_cycles, output='power')
    subtfr_h2 = tfr_array_morlet(block2_high, 500, freqs, n_cycles, output='power')
    subtfr_h3 = tfr_array_morlet(block3_high, 500, freqs, n_cycles, output='power')
    subtfr_h4 = tfr_array_morlet(block4_high, 500, freqs, n_cycles, output='power')
    subtfr_h5 = tfr_array_morlet(block5_high, 500, freqs, n_cycles, output='power')
    subtfr_h6 = tfr_array_morlet(block6_high, 500, freqs, n_cycles, output='power')
    
    tfr_block1_high[sub_high] = np.average(subtfr_h1,axis=0)
    tfr_block2_high[sub_high] = np.average(subtfr_h2,axis=0)
    tfr_block3_high[sub_high] = np.average(subtfr_h3,axis=0)
    tfr_block4_high[sub_high] = np.average(subtfr_h4,axis=0)
    tfr_block5_high[sub_high] = np.average(subtfr_h5,axis=0)
    tfr_block6_high[sub_high] = np.average(subtfr_h6,axis=0)

    for chl in range(62):
        for freq in range(len(freqs)):
            tfr_block1_high[sub_high, chl, freq] = 10 * np.log10(tfr_block1_high[sub_high, chl, freq] /
                                                    np.average(tfr_block1_high[sub_high, chl, freq, :100]))
            tfr_block2_high[sub_high, chl, freq] = 10 * np.log10(tfr_block2_high[sub_high, chl, freq] /
                                                    np.average(tfr_block2_high[sub_high, chl, freq, :100]))
            tfr_block3_high[sub_high, chl, freq] = 10 * np.log10(tfr_block3_high[sub_high, chl, freq] /
                                                    np.average(tfr_block3_high[sub_high, chl, freq, :100]))
            tfr_block4_high[sub_high, chl, freq] = 10 * np.log10(tfr_block4_high[sub_high, chl, freq] /
                                                    np.average(tfr_block4_high[sub_high, chl, freq, :100]))
            tfr_block5_high[sub_high, chl, freq] = 10 * np.log10(tfr_block5_high[sub_high, chl, freq] /
                                                    np.average(tfr_block5_high[sub_high, chl, freq, :100]))
            tfr_block6_high[sub_high, chl, freq] = 10 * np.log10(tfr_block6_high[sub_high, chl, freq] /
                                                    np.average(tfr_block6_high[sub_high, chl, freq, :100]))
            
#%%读取低组
filepath_low = 'E:\\shuju\\shiyan1\\chuli\\low'
tfr_block1_low = np.zeros([26, 63, 13, 750])
tfr_block2_low = np.zeros([26, 63, 13, 750])
tfr_block3_low = np.zeros([26, 63, 13, 750])
tfr_block4_low = np.zeros([26, 63, 13, 750])
tfr_block5_low = np.zeros([26, 63, 13, 750])
tfr_block6_low = np.zeros([26, 63, 13, 750])
tfr_low = np.zeros([27,7])

for sub_low in range(26):
    filename = filepath_low + '\\' + str(sub_low + 1) + '.h5'
    with h5py.File(filename, 'r') as f:
        block1_low = np.array(f['block1'])[:,:,0:750]
        block2_low = np.array(f['block2'])[:,:,0:750]
        block3_low = np.array(f['block3'])[:,:,0:750]
        block4_low = np.array(f['block4'])[:,:,0:750]
        block5_low = np.array(f['block5'])[:,:,0:750]
        block6_low = np.array(f['block6'])[:,:,0:750]  
        block1_low = np.delete(np.array(block1_low), [19], axis=1)
        block2_low = np.delete(np.array(block2_low), [19], axis=1)
        block3_low = np.delete(np.array(block3_low), [19], axis=1)
        block4_low = np.delete(np.array(block4_low), [19], axis=1)
        block5_low = np.delete(np.array(block5_low), [19], axis=1)
        block6_low = np.delete(np.array(block6_low), [19], axis=1)
        f.close() 
        
    freqs = np.arange(4,30,2)
    n_cycles = freqs / 2
    subtfr_l1 = tfr_array_morlet(block1_low, 500, freqs, n_cycles, output='power')
    subtfr_l2 = tfr_array_morlet(block2_low, 500, freqs, n_cycles, output='power')
    subtfr_l3 = tfr_array_morlet(block3_low, 500, freqs, n_cycles, output='power')
    subtfr_l4 = tfr_array_morlet(block4_low, 500, freqs, n_cycles, output='power')
    subtfr_l5 = tfr_array_morlet(block5_low, 500, freqs, n_cycles, output='power')
    subtfr_l6 = tfr_array_morlet(block6_low, 500, freqs, n_cycles, output='power')
    
    tfr_block1_low[sub_low] = np.average(subtfr_l1,axis=0)
    tfr_block2_low[sub_low] = np.average(subtfr_l2,axis=0)
    tfr_block3_low[sub_low] = np.average(subtfr_l3,axis=0)
    tfr_block4_low[sub_low] = np.average(subtfr_l4,axis=0)
    tfr_block5_low[sub_low] = np.average(subtfr_l5,axis=0)
    tfr_block6_low[sub_low] = np.average(subtfr_l6,axis=0)

    for chl in range(62):
        for freq in range(len(freqs)):
            tfr_block1_low[sub_low, chl, freq] = 10 * np.log10(tfr_block1_low[sub_low, chl, freq] /
                                                    np.average(tfr_block1_low[sub_low, chl, freq,  :100]))
            tfr_block2_low[sub_low, chl, freq] = 10 * np.log10(tfr_block2_low[sub_low, chl, freq] /
                                                    np.average(tfr_block2_low[sub_low, chl, freq,  :100]))
            tfr_block3_low[sub_low, chl, freq] = 10 * np.log10(tfr_block3_low[sub_low, chl, freq] /
                                                    np.average(tfr_block3_low[sub_low, chl, freq,  :100]))
            tfr_block4_low[sub_low, chl, freq] = 10 * np.log10(tfr_block4_low[sub_low, chl, freq] /
                                                    np.average(tfr_block4_low[sub_low, chl, freq,  :100]))
            tfr_block5_low[sub_low, chl, freq] = 10 * np.log10(tfr_block5_low[sub_low, chl, freq] /
                                                    np.average(tfr_block5_low[sub_low, chl, freq,  :100]))
            tfr_block6_low[sub_low, chl, freq] = 10 * np.log10(tfr_block6_low[sub_low, chl, freq] /
                                                    np.average(tfr_block6_low[sub_low, chl, freq,  :100]))
            
            
#%%
def plot_tfr_h_results(tfr_high, freqs, times, p=0.01, clusterp=0.05,clim=[-1, 1]):

 # 时频分析结果可视化
    fig, ax = plt.subplots(1, 1)
 
 # 绘制时频结果热⼒图
    im = ax.imshow(np.average(tfr_high, axis=0), cmap='RdBu_r', origin='lower',
    extent=[times[0], times[-1], freqs[0], freqs[-1]], clim=clim)
    ax.set_aspect('auto')
    cbar = fig.colorbar(im)
    cbar.set_label('dB', fontsize=12)
    ax.set_xlabel('Time (ms)', fontsize=16)
    ax.set_ylabel('Frequency (Hz)', fontsize=16)
    plt.show()

channels = [17,33,34]  #额顶叶
tfr_block1_high_selected = tfr_block1_high[:, channels, :, :]
tfr_block2_high_selected = tfr_block2_high[:, channels, :, :]
tfr_block3_high_selected = tfr_block3_high[:, channels, :, :]
tfr_block4_high_selected = tfr_block4_high[:, channels, :, :]
tfr_block5_high_selected = tfr_block5_high[:, channels, :, :]
tfr_block6_high_selected = tfr_block6_high[:, channels, :, :]

# 对受试者维度进行平均
tfr_block1_high_selected = np.average(tfr_block1_high_selected, axis=0)  
tfr_block2_high_selected = np.average(tfr_block2_high_selected, axis=0) 
tfr_block3_high_selected = np.average(tfr_block3_high_selected, axis=0) 
tfr_block4_high_selected = np.average(tfr_block4_high_selected, axis=0) 
tfr_block5_high_selected = np.average(tfr_block5_high_selected, axis=0) 
tfr_block6_high_selected = np.average(tfr_block6_high_selected, axis=0) 



freqs = np.arange(4, 30, 2)
times = np.arange(-500, 1000, 2)
plot_tfr_h_results(tfr_block1_high_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_h_results(tfr_block2_high_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_h_results(tfr_block3_high_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_h_results(tfr_block4_high_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_h_results(tfr_block5_high_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_h_results(tfr_block6_high_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])

#%%
def plot_tfr_l_results(tfr_low, freqs, times, p=0.01, clusterp=0.05,clim=[-1, 1]):

 # 时频分析结果可视化
    fig, ax = plt.subplots(1, 1)
 
 # 绘制时频结果热⼒图
    im = ax.imshow(np.average(tfr_low, axis=0), cmap='RdBu_r', origin='lower',
    extent=[times[0], times[-1], freqs[0], freqs[-1]], clim=clim)
    ax.set_aspect('auto')
    cbar = fig.colorbar(im)
    cbar.set_label('dB', fontsize=12)
    ax.set_xlabel('Time (ms)', fontsize=16)
    ax.set_ylabel('Frequency (Hz)', fontsize=16)
    plt.show()

channels = [17,33,34]  #额顶叶16,20,21,32,33   枕叶区18,36,37,62,63   
tfr_block1_low_selected = tfr_block1_low[:, channels, :, :]
tfr_block2_low_selected = tfr_block2_low[:, channels, :, :]
tfr_block3_low_selected = tfr_block3_low[:, channels, :, :]
tfr_block4_low_selected = tfr_block4_low[:, channels, :, :]
tfr_block5_low_selected = tfr_block5_low[:, channels, :, :]
tfr_block6_low_selected = tfr_block6_low[:, channels, :, :]

# 对受试者维度进行平均
tfr_block1_low_selected = np.average(tfr_block1_low_selected, axis=0)  
tfr_block2_low_selected = np.average(tfr_block2_low_selected, axis=0)  
tfr_block3_low_selected = np.average(tfr_block3_low_selected, axis=0)  
tfr_block4_low_selected = np.average(tfr_block4_low_selected, axis=0)  
tfr_block5_low_selected = np.average(tfr_block5_low_selected, axis=0)  
tfr_block6_low_selected = np.average(tfr_block6_low_selected, axis=0)  



freqs = np.arange(4, 30, 2)
times = np.arange(-500, 1000, 2)
plot_tfr_l_results(tfr_block1_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_l_results(tfr_block2_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_l_results(tfr_block3_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_l_results(tfr_block4_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_l_results(tfr_block5_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])
plot_tfr_l_results(tfr_block6_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-1, 1])

#%%
def plot_tfr_diff_results(tfr_high, tfr_low, freqs, times, p=0.01, clusterp=0.05,clim=[-2, 2]):

    n_freqs = len(freqs)
    n_times = len(times)
    stats_results = clusterbased_permutation_2d_2sided(tfr_high, tfr_low,p_threshold=p,clusterp_threshold=clusterp,iter=1000)
    print("Cluster permutation statistics:\n", stats_results)

 # 计算tfr差异
    tfr_diff = tfr_high - tfr_low
 # 时频分析结果可视化
    fig, ax = plt.subplots(1, 1)
 # 勾勒显著性区域
    padsats_results = np.zeros([n_freqs + 2, n_times + 2])
    padsats_results[1:n_freqs + 1, 1:n_times + 1] = stats_results
    x = np.concatenate(([times[0]-1], times, [times[-1]+1]))
    y = np.concatenate(([freqs[0]-1], freqs, [freqs[-1]+1]))
    X, Y = np.meshgrid(x, y)
    ax.contour(X, Y, padsats_results, [0.5], colors="red", alpha=0.9,
    linewidths=2, linestyles="dashed")
    ax.contour(X, Y, padsats_results, [-0.5], colors="blue", alpha=0.9,
    linewidths=2, linestyles="dashed")
 # 绘制时频结果热⼒图
    im = ax.imshow(np.average(tfr_diff, axis=0), cmap='RdBu_r', origin='lower',
    extent=[times[0], times[-1], freqs[0], freqs[-1]], clim=clim)
    ax.set_aspect('auto')
    cbar = fig.colorbar(im)
    cbar.set_label('$\Delta$dB', fontsize=12)
    ax.set_xlabel('Time (ms)', fontsize=16)
    ax.set_ylabel('Frequency (Hz)', fontsize=16)
    plt.show()

channels = [61,8,9]    

tfr_block1_high_selected = tfr_block1_high[:, channels, :, :]
tfr_block2_high_selected = tfr_block2_high[:, channels, :, :]
tfr_block3_high_selected = tfr_block3_high[:, channels, :, :]
tfr_block4_high_selected = tfr_block4_high[:, channels, :, :]
tfr_block5_high_selected = tfr_block5_high[:, channels, :, :]
tfr_block6_high_selected = tfr_block6_high[:, channels, :, :]

tfr_block1_low_selected = tfr_block1_low[:, channels, :, :]
tfr_block2_low_selected = tfr_block2_low[:, channels, :, :]
tfr_block3_low_selected = tfr_block3_low[:, channels, :, :]
tfr_block4_low_selected = tfr_block4_low[:, channels, :, :]
tfr_block5_low_selected = tfr_block5_low[:, channels, :, :]
tfr_block6_low_selected = tfr_block6_low[:, channels, :, :]

tfr_block1_high_selected = np.average(tfr_block1_high_selected, axis=0)  
tfr_block2_high_selected = np.average(tfr_block2_high_selected, axis=0) 
tfr_block3_high_selected = np.average(tfr_block3_high_selected, axis=0) 
tfr_block4_high_selected = np.average(tfr_block4_high_selected, axis=0) 
tfr_block5_high_selected = np.average(tfr_block5_high_selected, axis=0) 
tfr_block6_high_selected = np.average(tfr_block6_high_selected, axis=0) 

tfr_block1_low_selected = np.average(tfr_block1_low_selected, axis=0)  
tfr_block2_low_selected = np.average(tfr_block2_low_selected, axis=0)  
tfr_block3_low_selected = np.average(tfr_block3_low_selected, axis=0)  
tfr_block4_low_selected = np.average(tfr_block4_low_selected, axis=0)  
tfr_block5_low_selected = np.average(tfr_block5_low_selected, axis=0)  
tfr_block6_low_selected = np.average(tfr_block6_low_selected, axis=0) 

freqs = np.arange(4, 30, 2)
times = np.arange(-500, 1000, 2)
plot_tfr_diff_results(tfr_block1_high_selected, tfr_block1_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-2, 2])
plot_tfr_diff_results(tfr_block2_high_selected, tfr_block2_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-2, 2])
plot_tfr_diff_results(tfr_block3_high_selected, tfr_block3_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-2, 2])
plot_tfr_diff_results(tfr_block4_high_selected, tfr_block4_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-2, 2])
plot_tfr_diff_results(tfr_block5_high_selected, tfr_block5_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-2, 2])
plot_tfr_diff_results(tfr_block6_high_selected, tfr_block6_low_selected, freqs, times, p=0.01, clusterp=0.01, clim=[-2, 2])











