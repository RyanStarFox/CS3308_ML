#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子分析(FA)结果可视化
包含AIC/BIC模型选择曲线、最优值对比等功能
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.image as mpimg
import seaborn as sns

# 设置中文字体和数学公式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
# 设置英文字体为 Times New Roman
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False
# 启用数学文本渲染，使用 serif 字体（Times New Roman）
plt.rcParams['mathtext.fontset'] = 'stix'  # 使用 STIX 字体集，包含 Times New Roman 风格
plt.rcParams['mathtext.default'] = 'regular'
# 设置数学文本使用 serif 字体
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'


class FAPlotter:
    """
    FA绘图器
    用于可视化FA模型选择结果
    """
    
    def __init__(self, figsize=(10, 8)):
        """
        初始化绘图器
        
        Parameters:
        -----------
        figsize : tuple, default=(10, 8)
            默认图像大小
        """
        self.figsize = figsize
    
    def plot_model_selection(self, m_values, aic_values, bic_values,
                            aic_best_m=None, bic_best_m=None,
                            true_m=None, title="AIC/BIC模型选择", 
                            save_path=None, figsize=None):
        """
        绘制AIC/BIC随m变化的曲线，标注最优m*
        
        Parameters:
        -----------
        m_values : list or array
            因子数量列表
        aic_values : list or array
            AIC值列表
        bic_values : list or array
            BIC值列表
        aic_best_m : int, optional
            AIC选择的最优m*
        bic_best_m : int, optional
            BIC选择的最优m*
        true_m : int, optional
            真实因子数量
        title : str, default="AIC/BIC模型选择"
            图表标题
        save_path : str, optional
            保存路径
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (20, 8)
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # AIC曲线
        axes[0].plot(m_values, aic_values, 'bo-', linewidth=3, markersize=10, label='AIC')
        if aic_best_m is not None:
            axes[0].axvline(x=aic_best_m, color='blue', linestyle='--', 
                          linewidth=3, alpha=0.7, label=f'AIC最优 $m^*={aic_best_m}$')
            axes[0].plot(aic_best_m, aic_values[m_values.index(aic_best_m)], 
                        'b*', markersize=20, label='最优点')
        if true_m is not None:
            axes[0].axvline(x=true_m, color='green', linestyle=':', 
                          linewidth=3, alpha=0.7, label=f'真实 $m={true_m}$')
        axes[0].set_xlabel('因子数量 $m$', fontsize=18)
        axes[0].set_ylabel('$J_{\\text{AIC}}(m) = \\ln[p(X|\\Theta_m)] - d_m$', fontsize=18)
        axes[0].set_title('AIC模型选择', fontsize=20, fontweight='bold')
        axes[0].legend(fontsize=14)
        axes[0].tick_params(labelsize=16)
        axes[0].grid(True, alpha=0.3)
        
        # BIC曲线
        axes[1].plot(m_values, bic_values, 'ro-', linewidth=3, markersize=10, label='BIC')
        if bic_best_m is not None:
            axes[1].axvline(x=bic_best_m, color='red', linestyle='--', 
                          linewidth=3, alpha=0.7, label=f'BIC最优 $m^*={bic_best_m}$')
            axes[1].plot(bic_best_m, bic_values[m_values.index(bic_best_m)], 
                        'r*', markersize=20, label='最优点')
        if true_m is not None:
            axes[1].axvline(x=true_m, color='green', linestyle=':', 
                          linewidth=3, alpha=0.7, label=f'真实 $m={true_m}$')
        axes[1].set_xlabel('因子数量 $m$', fontsize=18)
        axes[1].set_ylabel('$J_{\\text{BIC}}(m) = \\ln[p(X|\\Theta_m)] - (\\ln N/2) \\cdot d_m$', fontsize=18)
        axes[1].set_title('BIC模型选择', fontsize=20, fontweight='bold')
        axes[1].legend(fontsize=14)
        axes[1].tick_params(labelsize=16)
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=22, fontweight='bold', y=1.02)
        plt.tight_layout(pad=3.0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图像已保存至: {save_path}")
        
        plt.close(fig)
    
    def plot_comparison(self, true_m, aic_best_m, bic_best_m,
                       title="AIC/BIC选择结果对比", save_path=None, figsize=None):
        """
        对比AIC/BIC选择的最优m*与真实m
        
        Parameters:
        -----------
        true_m : int
            真实因子数量
        aic_best_m : int
            AIC选择的最优m*
        bic_best_m : int
            BIC选择的最优m*
        title : str, default="AIC/BIC选择结果对比"
            图表标题
        save_path : str, optional
            保存路径
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (10, 6)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        methods = ['真实值', 'AIC选择', 'BIC选择']
        values = [true_m, aic_best_m, bic_best_m]
        colors = ['green', 'blue', 'red']
        
        bars = ax.bar(methods, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        
        # 添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value}', ha='center', va='bottom', fontsize=14, fontweight='bold')
        
        ax.set_ylabel('因子数量 $m$', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim([0, max(values) * 1.2])
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加准确率信息
        aic_correct = "✓" if aic_best_m == true_m else "✗"
        bic_correct = "✓" if bic_best_m == true_m else "✗"
        
        info_text = f"AIC准确: {aic_correct}  |  BIC准确: {bic_correct}"
        ax.text(0.5, 0.95, info_text, transform=ax.transAxes,
               ha='center', va='top', fontsize=11,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图像已保存至: {save_path}")
        
        plt.close(fig)
    
    def plot_multiple_experiments(self, experiment_results, 
                                  title="多实验设置下的模型选择结果",
                                  save_path=None, figsize=None):
        """
        可视化多个参数设置下的实验结果
        
        Parameters:
        -----------
        experiment_results : list of dict
            实验结果列表，每个dict包含：
            - 'name': 实验名称
            - 'true_m': 真实因子数量
            - 'aic_best_m': AIC选择的最优m*
            - 'bic_best_m': BIC选择的最优m*
            - 'N': 样本数量
            - 'n': 观测维度
            - 'sigma2': 噪声方差
        title : str
            图表标题
        save_path : str, optional
            保存路径
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (20, 10)
        
        n_experiments = len(experiment_results)
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        fig.suptitle(title, fontsize=24, fontweight='bold')
        
        # 提取数据
        exp_names = [exp['name'] for exp in experiment_results]
        true_ms = [exp['true_m'] for exp in experiment_results]
        aic_best_ms = [exp['aic_best_m'] for exp in experiment_results]
        bic_best_ms = [exp['bic_best_m'] for exp in experiment_results]
        
        x_pos = np.arange(len(exp_names))
        width = 0.25
        
        # 1. 实验参数信息表（放在左边）
        ax1 = axes[0]
        ax1.axis('tight')
        ax1.axis('off')
        
        table_data = []
        # 表格不支持LaTeX，使用Unicode上标字符 ² (U+00B2)
        headers = ['实验', 'N', 'n', '真实m', 'σ\u00B2', 'AIC选择', 'BIC选择']
        for i, exp in enumerate(experiment_results):
            row = [
                exp['name'],
                exp.get('N', 'N/A'),
                exp.get('n', 'N/A'),
                exp['true_m'],
                exp.get('sigma2', 'N/A'),
                exp['aic_best_m'],
                exp['bic_best_m']
            ]
            table_data.append(row)
        
        # 创建字体属性（大幅增大字体）
        # 中文使用支持中文的字体，英文使用 Times New Roman
        try:
            # 中文字体（用于中文文本）
            chinese_font = fm.FontProperties(family='sans-serif', size=18)
            chinese_font_bold = fm.FontProperties(family='sans-serif', size=18, weight='bold')
            # 英文字体（Times New Roman，用于英文文本）
            times_font_english = fm.FontProperties(family='serif', name='Times New Roman', size=18)
            times_font_bold_english = fm.FontProperties(family='serif', name='Times New Roman', 
                                                       size=18, weight='bold')
        except:
            # 如果找不到 Times New Roman，使用默认字体
            chinese_font = fm.FontProperties(family='sans-serif', size=18)
            chinese_font_bold = fm.FontProperties(family='sans-serif', size=18, weight='bold')
            times_font_english = fm.FontProperties(family='serif', size=18)
            times_font_bold_english = fm.FontProperties(family='serif', size=18, weight='bold')
        
        table = ax1.table(cellText=table_data, colLabels=headers,
                         cellLoc='center', loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(18)
        table.scale(1, 1.6)
        
        # 判断文本是否为中文的函数
        def contains_chinese(text):
            """判断文本是否包含中文字符"""
            if isinstance(text, (int, float)):
                return False
            text_str = str(text)
            for char in text_str:
                if '\u4e00' <= char <= '\u9fff':
                    return True
            return False
        
        # 设置表格字体
        for i in range(len(headers)):
            for j in range(len(table_data) + 1):
                cell = table[(j, i)]
                cell_text = cell.get_text().get_text()
                
                # 表头（第一行）：根据内容选择字体
                if j == 0:
                    table[(0, i)].set_facecolor('#4CAF50')  # 设置背景色
                    if contains_chinese(cell_text):
                        # 表头中的中文使用中文字体
                        cell.set_text_props(fontproperties=chinese_font_bold, color='white')
                    else:
                        # 表头中的英文/符号（如 N, n, σ²）使用Times New Roman
                        cell.set_text_props(fontproperties=times_font_bold_english, color='white')
                # 数据行：根据列和内容选择字体
                else:
                    if i == 0:  # 第一列（实验名称）是英文，使用Times New Roman
                        cell.set_text_props(fontproperties=times_font_english)
                    elif contains_chinese(cell_text):
                        # 数据中的中文使用中文字体
                        cell.set_text_props(fontproperties=chinese_font)
                    else:
                        # 数字或其他英文内容使用Times New Roman
                        cell.set_text_props(fontproperties=times_font_english)
        
        # 高亮正确选择
        for i, exp in enumerate(experiment_results):
            if exp['aic_best_m'] == exp['true_m']:
                table[(i+1, 5)].set_facecolor('#90EE90')
            if exp['bic_best_m'] == exp['true_m']:
                table[(i+1, 6)].set_facecolor('#90EE90')
        
        ax1.set_title('实验参数与结果汇总', fontsize=20, fontweight='bold', pad=20)
        
        # 2. 因子数量对比柱状图（放在右边）
        ax2 = axes[1]
        ax2.bar(x_pos - width, true_ms, width, label='真实$m$', color='green', alpha=0.7)
        ax2.bar(x_pos, aic_best_ms, width, label='AIC选择', color='blue', alpha=0.7)
        ax2.bar(x_pos + width, bic_best_ms, width, label='BIC选择', color='red', alpha=0.7)
        ax2.set_xlabel('实验设置', fontsize=18)
        ax2.set_ylabel('因子数量 $m$', fontsize=18)
        ax2.set_title('因子数量对比', fontsize=20, fontweight='bold')
        ax2.set_xticks(x_pos)
        # x轴标签使用Times New Roman（实验名称是英文）
        ax2.set_xticklabels(exp_names, rotation=45, ha='right', fontsize=16, 
                           fontfamily='serif', fontname='Times New Roman')
        ax2.legend(fontsize=16)
        ax2.tick_params(labelsize=16)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout(pad=2.5)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图像已保存至: {save_path}")
        
        plt.close(fig)
    
    def plot_log_likelihood_curve(self, m_values, log_likelihoods,
                                 title="对数似然随因子数量的变化",
                                 save_path=None, figsize=None):
        """
        绘制对数似然随因子数量变化的曲线
        
        Parameters:
        -----------
        m_values : list or array
            因子数量列表
        log_likelihoods : list or array
            对数似然值列表
        title : str
            图表标题
        save_path : str, optional
            保存路径
        figsize : tuple, optional
            图像大小
        """
        if figsize is None:
            figsize = (10, 6)
        
        plt.figure(figsize=figsize)
        plt.plot(m_values, log_likelihoods, 'go-', linewidth=2, markersize=8)
        plt.xlabel('因子数量 $m$', fontsize=12)
        plt.ylabel('对数似然 $\\ln[p(X|\\Theta_m)]$', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图像已保存至: {save_path}")
        
        plt.close()
    
    def combine_model_selection_plots(self, experiment_results, save_path=None, figsize=None):
        """
        直接生成包含8个实验的模型选择图（2列4行）
        
        Parameters:
        -----------
        experiment_results : list of dict
            实验结果列表，每个dict包含：
            - 'name': 实验名称
            - 'm_values': 因子数量列表
            - 'aic_values': AIC值列表
            - 'bic_values': BIC值列表
            - 'aic_best_m': AIC选择的最优m*
            - 'bic_best_m': BIC选择的最优m*
            - 'm_true': 真实因子数量
        save_path : str, optional
            保存路径
        figsize : tuple, optional
            图像大小
        """
        if len(experiment_results) != 8:
            raise ValueError(f"需要8个实验结果，但提供了{len(experiment_results)}个")
        
        if figsize is None:
            figsize = (26, 36)
        
        # 创建4行2列的子图，每个子图包含AIC和BIC两个曲线
        fig, axes = plt.subplots(4, 2, figsize=figsize)
        fig.suptitle('AIC/BIC模型选择结果汇总', fontsize=42, fontweight='bold', y=0.995)
        
        # 为每个实验绘制AIC和BIC曲线
        for idx, result in enumerate(experiment_results):
            row = idx // 2
            col = idx % 2
            ax = axes[row, col]
            
            m_values = result['m_values']
            aic_values = result['aic_values']
            bic_values = result['bic_values']
            aic_best_m = result.get('aic_best_m')
            bic_best_m = result.get('bic_best_m')
            true_m = result.get('m_true')
            exp_name = result.get('name', f'实验 {idx+1}')
            
            # 绘制AIC曲线（蓝色）
            ax.plot(m_values, aic_values, 'bo-', linewidth=4, markersize=12, 
                   label='AIC', alpha=0.8)
            if aic_best_m is not None:
                ax.axvline(x=aic_best_m, color='blue', linestyle='--', 
                          linewidth=3, alpha=0.7)
                ax.plot(aic_best_m, aic_values[m_values.index(aic_best_m)], 
                       'b*', markersize=22)
            
            # 绘制BIC曲线（红色）
            ax.plot(m_values, bic_values, 'ro-', linewidth=4, markersize=12, 
                   label='BIC', alpha=0.8)
            if bic_best_m is not None:
                ax.axvline(x=bic_best_m, color='red', linestyle='--', 
                          linewidth=3, alpha=0.7)
                ax.plot(bic_best_m, bic_values[m_values.index(bic_best_m)], 
                       'r*', markersize=22)
            
            # 绘制真实m（绿色虚线）
            if true_m is not None:
                ax.axvline(x=true_m, color='green', linestyle=':', 
                          linewidth=4, alpha=0.8, label=f'真实 $m={true_m}$')
            
            # 设置标签和标题（大幅增大字体）
            ax.set_xlabel('因子数量 $m$', fontsize=28)
            ax.set_ylabel('准则值', fontsize=28)
            ax.set_title(f'{exp_name}', fontsize=30, fontweight='bold', pad=12)
            ax.legend(fontsize=22, loc='best')
            ax.tick_params(labelsize=24)
            ax.grid(True, alpha=0.3)
        
        # 使用紧凑布局
        plt.tight_layout(pad=1.0, h_pad=1.5, w_pad=1.5)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"组合图像已保存至: {save_path}")
        
        plt.close(fig)


def example_usage():
    """使用示例"""
    print("=== FA绘图功能使用示例 ===\n")
    
    # 模拟数据
    m_values = [1, 2, 3, 4, 5]
    aic_values = [-500, -450, -400, -410, -420]
    bic_values = [-520, -480, -440, -460, -480]
    
    plotter = FAPlotter()
    
    # 1. 绘制模型选择曲线
    print("1. 绘制模型选择曲线")
    plotter.plot_model_selection(
        m_values, aic_values, bic_values,
        aic_best_m=3, bic_best_m=3, true_m=3,
        title="AIC/BIC模型选择示例"
    )
    
    # 2. 绘制对比图
    print("\n2. 绘制对比图")
    plotter.plot_comparison(
        true_m=3, aic_best_m=3, bic_best_m=3,
        title="选择结果对比示例"
    )
    
    # 3. 多实验对比
    print("\n3. 多实验对比")
    experiment_results = [
        {'name': 'Exp1', 'N': 100, 'n': 10, 'true_m': 3, 'sigma2': 0.1,
         'aic_best_m': 3, 'bic_best_m': 3},
        {'name': 'Exp2', 'N': 200, 'n': 20, 'true_m': 5, 'sigma2': 0.5,
         'aic_best_m': 5, 'bic_best_m': 4},
    ]
    plotter.plot_multiple_experiments(experiment_results)


if __name__ == "__main__":
    # 运行示例
    example_usage()
    
    print("\n=== 使用说明 ===")
    print("1. plot_model_selection() - 绘制AIC/BIC模型选择曲线")
    print("2. plot_comparison() - 对比AIC/BIC选择结果与真实值")
    print("3. plot_multiple_experiments() - 可视化多个实验结果")
    print("4. plot_log_likelihood_curve() - 绘制对数似然曲线")

