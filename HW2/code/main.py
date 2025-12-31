#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子分析(FA)模型选择实验主程序
整合数据生成、EM算法、模型选择和可视化模块
"""

import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from data_generate import FADataGenerator
from FA import FAModel
from analysis import ModelSelector
from plot import FAPlotter

# 设置图片保存路径
# 当前文件在 HW2/code/ 目录下，需要保存到 HW2/images/ 目录
BASE_DIR = Path(__file__).parent.parent  # HW2 目录
IMAGES_DIR = BASE_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)  # 如果目录不存在则创建
RESULTS_FILE = BASE_DIR / "results.json"  # 结果保存文件


def run_single_experiment(N, n, m_true, sigma2, m_range, random_state=42, verbose=True):
    """
    运行单个实验
    
    Parameters:
    -----------
    N : int
        样本数量
    n : int
        观测变量维度
    m_true : int
        真实因子数量
    sigma2 : float
        噪声方差
    m_range : range or list
        要测试的因子数量范围
    random_state : int, default=42
        随机种子
    verbose : bool, default=True
        是否打印详细信息
        
    Returns:
    --------
    result : dict
        实验结果字典
    """
    if verbose:
        print("=" * 60)
        print(f"实验设置: N={N}, n={n}, m_true={m_true}, σ²={sigma2}")
        print("=" * 60)
    
    # 1. 生成数据
    generator = FADataGenerator(
        N=N, n=n, m=m_true, sigma2=sigma2, 
        random_state=random_state
    )
    X, true_params = generator.generate_data(return_params=True)
    
    if verbose:
        print(f"\n数据生成完成，数据形状: {X.shape}")
    
    # 2. 模型选择
    selector = ModelSelector(max_iter=100, tol=1e-4, random_state=random_state)
    
    # AIC选择
    aic_best_m, aic_model, aic_results = selector.select_by_aic(X, m_range)
    
    # BIC选择
    bic_best_m, bic_model, bic_results = selector.select_by_bic(X, m_range)
    
    # 提取结果数据用于绘图
    m_values = sorted(aic_results.keys())
    aic_values = [aic_results[m]['aic'] for m in m_values]
    bic_values = [bic_results[m]['bic'] for m in m_values]
    log_likelihoods = [aic_results[m]['log_likelihood'] for m in m_values]
    
    # 3. 整理结果
    result = {
        'N': N,
        'n': n,
        'm_true': m_true,
        'sigma2': sigma2,
        'aic_best_m': aic_best_m,
        'bic_best_m': bic_best_m,
        'aic_results': aic_results,
        'bic_results': bic_results,
        'm_values': m_values,
        'aic_values': aic_values,
        'bic_values': bic_values,
        'log_likelihoods': log_likelihoods,
        'aic_model': aic_model,
        'bic_model': bic_model,
        'true_params': true_params
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print("实验结果总结")
        print(f"{'='*60}")
        print(f"真实因子数量: {m_true}")
        print(f"AIC选择的最优m*: {aic_best_m}")
        print(f"BIC选择的最优m*: {bic_best_m}")
        print(f"AIC准确: {'✓' if aic_best_m == m_true else '✗'}")
        print(f"BIC准确: {'✓' if bic_best_m == m_true else '✗'}")
        print(f"{'='*60}\n")
    
    return result


def clean_result_for_json(result):
    """
    清理结果数据，移除不可JSON序列化的对象
    
    Parameters:
    -----------
    result : dict
        原始结果字典
        
    Returns:
    --------
    cleaned_result : dict
        清理后的结果字典
    """
    cleaned = {
        'name': result.get('name', ''),
        'N': int(result['N']),
        'n': int(result['n']),
        'm_true': int(result['m_true']),
        'sigma2': float(result['sigma2']),
        'aic_best_m': int(result['aic_best_m']),
        'bic_best_m': int(result['bic_best_m']),
        'm_values': [int(m) for m in result['m_values']],
        'aic_values': [float(v) for v in result['aic_values']],
        'bic_values': [float(v) for v in result['bic_values']],
        'log_likelihoods': [float(v) for v in result['log_likelihoods']],
        'aic_correct': result['aic_best_m'] == result['m_true'],
        'bic_correct': result['bic_best_m'] == result['m_true'],
        'aic_results': {},
        'bic_results': {}
    }
    
    # 清理AIC结果
    for m, aic_res in result['aic_results'].items():
        cleaned['aic_results'][int(m)] = {
            'm': int(aic_res['m']),
            'log_likelihood': float(aic_res['log_likelihood']),
            'd_m': int(aic_res['d_m']),
            'aic': float(aic_res['aic']),
            'converged': bool(aic_res['converged']),
            'n_iter': int(aic_res['n_iter'])
        }
    
    # 清理BIC结果
    for m, bic_res in result['bic_results'].items():
        cleaned['bic_results'][int(m)] = {
            'm': int(bic_res['m']),
            'log_likelihood': float(bic_res['log_likelihood']),
            'd_m': int(bic_res['d_m']),
            'bic': float(bic_res['bic']),
            'converged': bool(bic_res['converged']),
            'n_iter': int(bic_res['n_iter'])
        }
    
    return cleaned


def save_results_to_json(all_results, filename=None):
    """
    将实验结果保存为JSON文件
    
    Parameters:
    -----------
    all_results : list of dict
        所有实验结果列表
    filename : str or Path, optional
        保存文件名，如果为None则使用默认路径
    """
    if filename is None:
        filename = RESULTS_FILE
    
    # 清理结果数据
    cleaned_results = [clean_result_for_json(r) for r in all_results]
    
    # 计算统计信息
    n_experiments = len(cleaned_results)
    aic_correct = sum(1 for r in cleaned_results if r['aic_correct'])
    bic_correct = sum(1 for r in cleaned_results if r['bic_correct'])
    
    # 构建完整的JSON数据
    json_data = {
        'experiment_info': {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_experiments': n_experiments,
            'aic_accuracy': f"{aic_correct}/{n_experiments} ({aic_correct/n_experiments*100:.1f}%)",
            'bic_accuracy': f"{bic_correct}/{n_experiments} ({bic_correct/n_experiments*100:.1f}%)"
        },
        'results': cleaned_results
    }
    
    # 保存为JSON文件
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n实验结果已保存至: {filename}")
    return filename


def run_multiple_experiments(experiment_settings, save_plots=True, save_json=True):
    """
    运行多个实验设置
    
    Parameters:
    -----------
    experiment_settings : list of dict
        实验设置列表，每个dict包含N, n, m_true, sigma2, m_range, random_state
    save_plots : bool, default=True
        是否保存图像
        
    Returns:
    --------
    all_results : list of dict
        所有实验结果
    """
    print("=" * 70)
    print("开始运行多个实验设置")
    print("=" * 70)
    
    all_results = []
    experiment_names = []
    
    for i, setting in enumerate(experiment_settings):
        exp_name = setting.get('name', f'Experiment_{i+1}')
        experiment_names.append(exp_name)
        
        print(f"\n{'#'*70}")
        print(f"实验 {i+1}: {exp_name}")
        print(f"{'#'*70}")
        
        result = run_single_experiment(
            N=setting['N'],
            n=setting['n'],
            m_true=setting['m_true'],
            sigma2=setting['sigma2'],
            m_range=setting['m_range'],
            random_state=setting.get('random_state', 42 + i),
            verbose=True
        )
        
        result['name'] = exp_name
        all_results.append(result)
    
    # 生成综合报告
    print("\n" + "=" * 70)
    print("所有实验结果汇总")
    print("=" * 70)
    
    aic_correct = sum(1 for r in all_results if r['aic_best_m'] == r['m_true'])
    bic_correct = sum(1 for r in all_results if r['bic_best_m'] == r['m_true'])
    n_experiments = len(all_results)
    
    print(f"\n总实验数: {n_experiments}")
    print(f"AIC准确率: {aic_correct}/{n_experiments} ({aic_correct/n_experiments*100:.1f}%)")
    print(f"BIC准确率: {bic_correct}/{n_experiments} ({bic_correct/n_experiments*100:.1f}%)")
    
    print("\n详细结果:")
    print("-" * 70)
    print(f"{'实验名称':<15} {'N':<5} {'n':<5} {'真实m':<8} {'σ²':<8} {'AIC选择':<10} {'BIC选择':<10} {'AIC':<6} {'BIC':<6}")
    print("-" * 70)
    for r in all_results:
        aic_ok = "✓" if r['aic_best_m'] == r['m_true'] else "✗"
        bic_ok = "✓" if r['bic_best_m'] == r['m_true'] else "✗"
        print(f"{r['name']:<15} {r['N']:<5} {r['n']:<5} {r['m_true']:<8} "
              f"{r['sigma2']:<8.2f} {r['aic_best_m']:<10} {r['bic_best_m']:<10} "
              f"{aic_ok:<6} {bic_ok:<6}")
    
    # 可视化
    if save_plots:
        plotter = FAPlotter()
        
        # 为每个实验绘制单独的图
        for i, result in enumerate(all_results):
            print(f"\n生成实验 {i+1} 的可视化图像...")
            plotter.plot_model_selection(
                m_values=result['m_values'],
                aic_values=result['aic_values'],
                bic_values=result['bic_values'],
                aic_best_m=result['aic_best_m'],
                bic_best_m=result['bic_best_m'],
                true_m=result['m_true'],
                title=f"{result['name']} - AIC/BIC模型选择",
                save_path=str(IMAGES_DIR / f"fa_model_selection_{i+1}.png") if save_plots else None
            )
            
            plotter.plot_comparison(
                true_m=result['m_true'],
                aic_best_m=result['aic_best_m'],
                bic_best_m=result['bic_best_m'],
                title=f"{result['name']} - 选择结果对比",
                save_path=str(IMAGES_DIR / f"fa_comparison_{i+1}.png") if save_plots else None
            )
        
        # 绘制综合对比图
        print("\n生成综合对比图...")
        experiment_summary = [
            {
                'name': r['name'],
                'N': r['N'],
                'n': r['n'],
                'true_m': r['m_true'],
                'sigma2': r['sigma2'],
                'aic_best_m': r['aic_best_m'],
                'bic_best_m': r['bic_best_m']
            }
            for r in all_results
        ]
        
        plotter.plot_multiple_experiments(
            experiment_summary,
            title="多实验设置下的AIC/BIC模型选择结果",
            save_path=str(IMAGES_DIR / "fa_multiple_experiments.png") if save_plots else None
        )
        
        # 直接生成组合的8张模型选择图
        print("\n生成组合的模型选择图...")
        experiment_data_for_combined = [
            {
                'name': r['name'],
                'm_values': r['m_values'],
                'aic_values': r['aic_values'],
                'bic_values': r['bic_values'],
                'aic_best_m': r['aic_best_m'],
                'bic_best_m': r['bic_best_m'],
                'm_true': r['m_true']
            }
            for r in all_results
        ]
        plotter.combine_model_selection_plots(
            experiment_data_for_combined,
            save_path=str(IMAGES_DIR / "fa_model_selection_combined.png") if save_plots else None
        )
    
    # 保存结果为JSON
    if save_json:
        save_results_to_json(all_results)
    
    return all_results


def main():
    """
    主函数
    定义实验设置并运行实验
    """
    print("=" * 70)
    print("因子分析(FA)模型选择实验")
    print("使用AIC和BIC选择最优因子数量")
    print("=" * 70)
    
    # 定义多个实验设置
    # 根据题目要求：N=100, n=10, m=3, σ²=0.1, M=5
    experiment_settings = [
        {
            'name': 'Baseline',
            'N': 100,
            'n': 10,
            'm_true': 3,
            'sigma2': 0.1,
            'm_range': range(1, 6),  # M=5
            'random_state': 42
        },
        {
            'name': 'Large N',
            'N': 200,
            'n': 10,
            'm_true': 3,
            'sigma2': 0.1,
            'm_range': range(1, 6),
            'random_state': 43
        },
        {
            'name': 'Large n',
            'N': 100,
            'n': 20,
            'm_true': 3,
            'sigma2': 0.1,
            'm_range': range(1, 6),
            'random_state': 44
        },
        {
            'name': 'Large m',
            'N': 100,
            'n': 10,
            'm_true': 5,
            'sigma2': 0.1,
            'm_range': range(1, 8),
            'random_state': 45
        },
        {
            'name': 'High Noise',
            'N': 100,
            'n': 10,
            'm_true': 3,
            'sigma2': 0.5,
            'm_range': range(1, 6),
            'random_state': 46
        },
        {
            'name': 'Low Noise',
            'N': 100,
            'n': 10,
            'm_true': 3,
            'sigma2': 0.01,
            'm_range': range(1, 6),
            'random_state': 47
        },
        {
            'name': 'Small N',
            'N': 20,
            'n': 10,
            'm_true': 3,
            'sigma2': 0.1,
            'm_range': range(1, 6),
            'random_state': 48
        },
        {
            'name': 'Large n',
            'N': 100,
            'n': 80,
            'm_true': 3,
            'sigma2': 0.1,
            'm_range': range(1, 6),
            'random_state': 49
        },
    ]
    
    # 运行所有实验
    all_results = run_multiple_experiments(experiment_settings, save_plots=True)
    
    # 最终总结
    print("\n" + "=" * 70)
    print("实验完成！")
    print("=" * 70)
    print("\n实验流程:")
    print("1. data_generate.py - 生成FA模拟数据")
    print("2. FA.py - 使用EM算法估计FA模型参数")
    print("3. analysis.py - 使用AIC/BIC进行模型选择")
    print("4. plot.py - 可视化模型选择结果")
    print("5. main.py - 整合所有模块，运行完整实验")
    
    return all_results


if __name__ == "__main__":
    results = main()

