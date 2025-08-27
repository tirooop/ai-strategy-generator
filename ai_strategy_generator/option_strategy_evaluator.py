#!/usr/bin/env python
"""
OptionStrategyEvaluator - 策略评估器
用于评估和选择最佳的期权策略
"""

import os
import sys
import json
import logging
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any, Union, Tuple
import glob

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入AI路由器
try:
    from utils.ai_router import AIRouterSync
except ImportError as e:
    print(f"错误: 无法导入AI路由器: {e}")
    print("请确保utils/ai_router.py存在")
    sys.exit(1)

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/option_strategy_evaluator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OptionStrategyEvaluator:
    """
    期权策略评估器
    用于评估策略性能并选择最佳策略
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化策略评估器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_path = config_path or os.path.join("config", "warmachine_community_config.json")
        self.config = self._load_config()
        
        # 初始化AI路由器
        self.ai_router = AIRouterSync(self.config.get("ai", {}))
        
        # 结果目录
        self.results_dir = os.path.join("results", "evaluations")
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 策略保存目录
        self.strategies_dir = self.config.get("strategies_dir", "strategies")
        
        # 最优策略目录
        self.best_strategies_dir = os.path.join(self.strategies_dir, "best")
        os.makedirs(self.best_strategies_dir, exist_ok=True)
        
        # 评估指标权重
        self.evaluation_weights = self.config.get("evaluation_weights", {
            "sharpe_ratio": 0.35,
            "total_return": 0.25,
            "max_drawdown": 0.15,
            "win_rate": 0.15,
            "total_trades": 0.10
        })
        
        # 最小交易次数要求
        self.min_trades = self.config.get("min_trades", 5)
        
        # 提取阈值
        self.threshold = {
            "sharpe_ratio": self.config.get("sharpe_threshold", 0.8),  # 最小夏普比率
            "total_return": self.config.get("return_threshold", 0.05),  # 最小回报率
            "max_drawdown": self.config.get("drawdown_threshold", -0.2),  # 最大回撤限制
            "win_rate": self.config.get("win_rate_threshold", 0.4)  # 最小胜率
        }
        
        logger.info("期权策略评估器初始化完成")
    
    def _load_config(self) -> Dict:
        """
        加载配置文件
        
        Returns:
            配置字典
        """
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                logger.info(f"已加载配置文件: {self.config_path}")
                return config
            else:
                # 尝试加载标准配置
                standard_config_path = os.path.join("config", "warmachine_config.json")
                if os.path.exists(standard_config_path):
                    with open(standard_config_path, "r", encoding="utf-8") as f:
                        config = json.load(f)
                    logger.info(f"已加载标准配置文件: {standard_config_path}")
                    return config
                else:
                    logger.warning("找不到配置文件，使用默认配置")
                    return {}
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return {}
    
    def _load_backtest_results(self, backtest_results_dir: str) -> Dict[str, Dict]:
        """
        加载回测结果
        
        Args:
            backtest_results_dir: 回测结果目录
            
        Returns:
            策略与回测结果字典
        """
        results = {}
        result_files = glob.glob(os.path.join(backtest_results_dir, "*_result_*.json"))
        
        for result_file in result_files:
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    result = json.load(f)
                
                strategy_name = os.path.basename(result_file).split("_result_")[0]
                strategy_files = glob.glob(os.path.join(self.strategies_dir, f"{strategy_name}.py"))
                
                if strategy_files:
                    strategy_file = strategy_files[0]
                    results[strategy_file] = result
                    logger.info(f"加载回测结果: {strategy_file}")
                else:
                    logger.warning(f"找不到策略文件: {strategy_name}")
            except Exception as e:
                logger.error(f"加载回测结果文件 {result_file} 失败: {e}")
        
        return results
    
    def _normalize_metric(self, value: float, metric_name: str, all_values: List[float]) -> float:
        """
        归一化指标值
        
        Args:
            value: 指标值
            metric_name: 指标名称
            all_values: 所有策略的该指标值
            
        Returns:
            归一化后的值 (0-1)
        """
        if not all_values:
            return 0.0
            
        try:
            min_val = min(all_values)
            max_val = max(all_values)
            
            # 如果最大值等于最小值，返回1.0
            if max_val == min_val:
                return 1.0
                
            # 对于max_drawdown，较小的值更好
            if metric_name == "max_drawdown":
                # 将值反转，使得较小的回撤得分更高
                return (value - min_val) / (max_val - min_val)
            # 对于其他指标，较大的值更好
            else:
                return (value - min_val) / (max_val - min_val)
        except Exception as e:
            logger.error(f"归一化指标 {metric_name} 失败: {e}")
            return 0.0
    
    def _calculate_total_score(self, result: Dict, all_results: List[Dict]) -> float:
        """
        计算策略的总评分
        
        Args:
            result: 单个策略的回测结果
            all_results: 所有策略的回测结果
            
        Returns:
            总评分 (0-1)
        """
        total_score = 0.0
        
        try:
            # 提取所有策略的指标值
            metrics = {}
            for metric in self.evaluation_weights.keys():
                if metric == "max_drawdown":
                    # 对于max_drawdown，取绝对值进行归一化
                    metrics[metric] = [abs(r.get(metric, 0)) for r in all_results]
                else:
                    metrics[metric] = [r.get(metric, 0) for r in all_results]
            
            # 计算每个指标的归一化得分
            for metric, weight in self.evaluation_weights.items():
                if metric == "max_drawdown":
                    # 对于max_drawdown，值越小（绝对值越大）越好
                    value = abs(result.get(metric, 0))
                else:
                    value = result.get(metric, 0)
                
                normalized_score = self._normalize_metric(value, metric, metrics[metric])
                total_score += normalized_score * weight
        except Exception as e:
            logger.error(f"计算总评分失败: {e}")
        
        return total_score
    
    def evaluate_strategies(self, backtest_results: Dict[str, Dict]) -> List[Tuple[str, Dict, float]]:
        """
        评估策略，计算得分并排序
        
        Args:
            backtest_results: 策略回测结果字典
            
        Returns:
            排序后的(策略文件, 回测结果, 评分)元组列表
        """
        try:
            # 过滤有效结果
            valid_results = {}
            for strategy_file, result in backtest_results.items():
                if (result.get("success", False) and 
                    result.get("total_trades", 0) >= self.min_trades and
                    result.get("sharpe_ratio", 0) >= self.threshold["sharpe_ratio"] and
                    result.get("total_return", 0) >= self.threshold["total_return"] and
                    result.get("max_drawdown", 0) >= self.threshold["max_drawdown"] and
                    result.get("win_rate", 0) >= self.threshold["win_rate"]):
                    valid_results[strategy_file] = result
            
            if not valid_results:
                logger.warning("没有满足阈值条件的策略")
                return []
            
            # 计算所有策略的分数
            all_results = list(valid_results.values())
            scored_strategies = []
            
            for strategy_file, result in valid_results.items():
                score = self._calculate_total_score(result, all_results)
                scored_strategies.append((strategy_file, result, score))
            
            # 按得分排序
            sorted_strategies = sorted(scored_strategies, key=lambda x: x[2], reverse=True)
            
            logger.info(f"评估了 {len(sorted_strategies)} 个策略")
            return sorted_strategies
            
        except Exception as e:
            logger.error(f"评估策略失败: {e}")
            return []
    
    def save_best_strategies(self, 
                            evaluated_strategies: List[Tuple[str, Dict, float]], 
                            top_n: int = 3, 
                            symbol: str = None) -> List[str]:
        """
        保存最佳策略
        
        Args:
            evaluated_strategies: 评估后的策略列表
            top_n: 要保存的最佳策略数量
            symbol: 如果指定，则只保存指定标的的策略
            
        Returns:
            保存的策略文件路径列表
        """
        saved_strategies = []
        
        try:
            # 限制数量
            strategies_to_save = evaluated_strategies[:top_n]
            
            # 如果指定了symbol，过滤策略
            if symbol:
                strategies_to_save = [s for s in strategies_to_save if symbol.upper() in os.path.basename(s[0])]
            
            # 保存最佳策略
            for strategy_file, result, score in strategies_to_save:
                try:
                    strategy_name = os.path.basename(strategy_file)
                    
                    # 添加得分到文件名
                    score_str = f"{score:.2f}".replace(".", "_")
                    best_strategy_name = f"best_{score_str}_{strategy_name}"
                    best_strategy_path = os.path.join(self.best_strategies_dir, best_strategy_name)
                    
                    # 复制策略文件
                    with open(strategy_file, "r", encoding="utf-8") as src:
                        with open(best_strategy_path, "w", encoding="utf-8") as dst:
                            dst.write(src.read())
                    
                    logger.info(f"保存最佳策略: {best_strategy_path}, 得分: {score:.2f}")
                    saved_strategies.append(best_strategy_path)
                    
                except Exception as e:
                    logger.error(f"保存策略 {strategy_file} 失败: {e}")
            
            return saved_strategies
            
        except Exception as e:
            logger.error(f"保存最佳策略失败: {e}")
            return []
    
    def generate_strategy_summary(self, 
                                 strategy_file: str, 
                                 result: Dict, 
                                 score: float) -> str:
        """
        生成策略摘要
        
        Args:
            strategy_file: 策略文件路径
            result: 回测结果
            score: 策略得分
            
        Returns:
            策略摘要文本
        """
        try:
            strategy_name = os.path.basename(strategy_file).replace(".py", "")
            
            # 提取关键指标
            total_return = result.get("total_return", 0)
            sharpe_ratio = result.get("sharpe_ratio", 0)
            max_drawdown = result.get("max_drawdown", 0)
            win_rate = result.get("win_rate", 0)
            total_trades = result.get("total_trades", 0)
            
            # 策略描述摘要
            strategy_content = ""
            try:
                with open(strategy_file, "r", encoding="utf-8") as f:
                    strategy_content = f.read()
            except:
                strategy_content = f"无法读取策略文件 {strategy_file}"
            
            # 使用AI生成策略摘要
            prompt = f"""
作为专业的期权交易策略分析师，请针对以下期权策略生成一份简短摘要(100字以内)，包括:

1. 策略类型和基本逻辑分析
2. 策略优势和风险点评估
3. 适合的市场环境

策略名称: {strategy_name}
策略回测结果:
- 总回报率: {total_return:.2%}
- 夏普比率: {sharpe_ratio:.2f}
- 最大回撤: {max_drawdown:.2%}
- 胜率: {win_rate:.2%}
- 总交易次数: {total_trades}
- 综合评分: {score:.2f}/1.0

以下是策略代码的部分内容:
{strategy_content[:1000]}...

请提供一个简洁、专业的分析摘要，不需要包含回测数据。
            """
            
            try:
                summary = self.ai_router.ask(prompt)
                logger.info(f"为策略 {strategy_name} 生成了AI摘要")
                return summary
            except Exception as e:
                logger.error(f"生成策略 {strategy_name} 的AI摘要失败: {e}")
                # 生成一个基本的摘要
                return f"{strategy_name} 是一个期权交易策略，在回测中表现出 {total_return:.2%} 的回报率和 {sharpe_ratio:.2f} 的夏普比率。策略胜率为 {win_rate:.2%}，最大回撤 {max_drawdown:.2%}。"
                
        except Exception as e:
            logger.error(f"生成策略摘要失败: {e}")
            return f"策略摘要生成失败: {e}"
    
    def generate_evaluation_report(self, 
                                  evaluated_strategies: List[Tuple[str, Dict, float]], 
                                  output_file: str = None) -> str:
        """
        生成策略评估报告
        
        Args:
            evaluated_strategies: 评估后的策略列表
            output_file: 输出文件路径，若不指定则自动生成
            
        Returns:
            报告文件路径
        """
        try:
            # 生成报告文件名
            if not output_file:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = os.path.join(self.results_dir, f"strategy_evaluation_{timestamp}.md")
            
            # 整理策略信息
            strategies_info = []
            for i, (strategy_file, result, score) in enumerate(evaluated_strategies[:10], 1):
                strategy_name = os.path.basename(strategy_file).replace(".py", "")
                
                # 提取关键指标
                total_return = result.get("total_return", 0)
                sharpe_ratio = result.get("sharpe_ratio", 0)
                max_drawdown = result.get("max_drawdown", 0)
                win_rate = result.get("win_rate", 0)
                total_trades = result.get("total_trades", 0)
                
                # 生成策略摘要
                summary = self.generate_strategy_summary(strategy_file, result, score)
                
                strategies_info.append({
                    "rank": i,
                    "name": strategy_name,
                    "file": strategy_file,
                    "total_return": total_return,
                    "sharpe_ratio": sharpe_ratio,
                    "max_drawdown": max_drawdown,
                    "win_rate": win_rate,
                    "total_trades": total_trades,
                    "score": score,
                    "summary": summary
                })
            
            # 生成报告内容
            report_content = f"""# 期权策略评估报告
生成时间: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 评估标准
- 夏普比率权重: {self.evaluation_weights.get("sharpe_ratio", 0.35)}
- 总回报率权重: {self.evaluation_weights.get("total_return", 0.25)}
- 最大回撤权重: {self.evaluation_weights.get("max_drawdown", 0.15)}
- 胜率权重: {self.evaluation_weights.get("win_rate", 0.15)}
- a交易次数权重: {self.evaluation_weights.get("total_trades", 0.10)}

## 最佳策略排名

"""
            
            # 添加每个策略的详细信息
            for info in strategies_info:
                report_content += f"""### {info['rank']}. {info['name']} (得分: {info['score']:.2f})

**性能指标:**
- 总回报率: {info['total_return']:.2%}
- 夏普比率: {info['sharpe_ratio']:.2f}
- 最大回撤: {info['max_drawdown']:.2%}
- 胜率: {info['win_rate']:.2%}
- 总交易次数: {info['total_trades']}

**策略摘要:**
{info['summary']}

**策略文件:** `{info['file']}`

----

"""
            
            # 写入报告文件
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(report_content)
                
            logger.info(f"评估报告已保存到: {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"生成评估报告失败: {e}")
            return ""
    
    def evaluate_from_directory(self, 
                              backtest_results_dir: str, 
                              top_n: int = 3, 
                              symbol: str = None) -> Dict:
        """
        从目录加载回测结果并评估策略
        
        Args:
            backtest_results_dir: 回测结果目录
            top_n: 要保存的最佳策略数量
            symbol: 如果指定，则只评估指定标的的策略
            
        Returns:
            评估结果字典
        """
        try:
            # 加载回测结果
            backtest_results = self._load_backtest_results(backtest_results_dir)
            
            if not backtest_results:
                logger.warning(f"目录 {backtest_results_dir} 中没有找到回测结果")
                return {"success": False, "error": "没有找到回测结果"}
            
            # 如果指定了symbol，过滤结果
            if symbol:
                filtered_results = {}
                for strategy_file, result in backtest_results.items():
                    if symbol.upper() in os.path.basename(strategy_file).upper():
                        filtered_results[strategy_file] = result
                backtest_results = filtered_results
            
            # 评估策略
            evaluated_strategies = self.evaluate_strategies(backtest_results)
            
            if not evaluated_strategies:
                logger.warning("没有符合条件的策略")
                return {"success": False, "error": "没有符合条件的策略"}
            
            # 保存最佳策略
            best_strategies = self.save_best_strategies(evaluated_strategies, top_n, symbol)
            
            # 生成评估报告
            report_file = self.generate_evaluation_report(evaluated_strategies)
            
            return {
                "success": True,
                "evaluated_count": len(evaluated_strategies),
                "best_strategies": best_strategies,
                "report_file": report_file
            }
            
        except Exception as e:
            logger.error(f"从目录评估策略失败: {e}")
            return {"success": False, "error": str(e)}

# 直接运行时的示例用法
if __name__ == "__main__":
    # 确保日志目录存在
    os.makedirs("logs", exist_ok=True)
    
    # 创建策略评估器
    evaluator = OptionStrategyEvaluator()
    
    # 从目录评估策略
    results_dir = os.path.join("results", "backtests")
    
    if os.path.exists(results_dir):
        result = evaluator.evaluate_from_directory(results_dir, top_n=3)
        
        if result.get("success", False):
            print(f"评估了 {result.get('evaluated_count')} 个策略")
            print(f"最佳策略:")
            for strategy in result.get("best_strategies", []):
                print(f"  - {strategy}")
            print(f"报告文件: {result.get('report_file')}")
        else:
            print(f"评估失败: {result.get('error')}")
    else:
        print(f"回测结果目录 {results_dir} 不存在") 