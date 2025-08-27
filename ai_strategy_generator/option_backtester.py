#!/usr/bin/env python
"""
OptionBacktester - 期权策略回测引擎
用于回测AI生成的期权交易策略
"""

import os
import sys
import json
import logging
import datetime
import importlib.util
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any, Union, Tuple
import time
import glob

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/option_backtest.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OptionBacktester:
    """
    期权策略回测引擎
    用于回测期权交易策略性能
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化回测引擎
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_path = config_path or os.path.join("config", "warmachine_community_config.json")
        self.config = self._load_config()
        
        # 策略目录
        self.strategies_dir = self.config.get("strategies_dir", "strategies")
        
        # 回测结果目录
        self.results_dir = os.path.join("results", "backtests")
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 回测参数
        self.default_params = {
            "initial_capital": 100000,  # 初始资金
            "commission": 0.0035,       # 交易手续费
            "slippage": 0.01,           # 滑点
            "data_start": "2022-01-01", # 数据开始日期
            "data_end": None,           # 数据结束日期，默认为当前日期
            "option_data_source": "simulated"  # 期权数据来源: real, simulated
        }
        
        # 合并配置文件中的参数
        self.backtest_params = {**self.default_params, **self.config.get("backtest_params", {})}
        
        logger.info("期权回测引擎初始化完成")
    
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
    
    def _load_strategy(self, strategy_file: str):
        """
        动态加载策略文件
        
        Args:
            strategy_file: 策略文件路径
            
        Returns:
            策略类
        """
        try:
            # 提取文件名和模块名
            if not os.path.isabs(strategy_file):
                strategy_file = os.path.join(os.getcwd(), strategy_file)
            
            module_name = os.path.basename(strategy_file).replace(".py", "")
            
            # 动态加载模块
            spec = importlib.util.spec_from_file_location(module_name, strategy_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # 查找策略类
            strategy_class = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, type) and "Strategy" in attr_name:
                    strategy_class = attr
                    break
            
            if not strategy_class:
                logger.error(f"在文件 {strategy_file} 中未找到策略类")
                return None
                
            return strategy_class
            
        except Exception as e:
            logger.error(f"加载策略文件 {strategy_file} 失败: {e}")
            return None
    
    def _get_historical_data(self, symbol: str, start_date: str, end_date: str = None) -> pd.DataFrame:
        """
        获取历史数据
        
        Args:
            symbol: 交易标的
            start_date: 开始日期
            end_date: 结束日期，默认为当前日期
            
        Returns:
            历史数据DataFrame
        """
        try:
            # 设置默认结束日期为当前日期
            if not end_date:
                end_date = datetime.datetime.now().strftime("%Y-%m-%d")
            
            # 模拟数据生成
            # 注意: 在实际项目中，这里应该从数据库或API获取真实数据
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            date_range = date_range[date_range.dayofweek < 5]  # 只保留工作日
            
            # 生成模拟价格数据
            np.random.seed(42)  # 确保可重现性
            prices = []
            price = 100 + np.random.rand() * 100  # 随机起始价格
            
            for _ in range(len(date_range)):
                # 生成随机价格变动
                change = np.random.normal(0, 0.015)
                price *= (1 + change)
                prices.append(price)
            
            # 创建数据框
            data = pd.DataFrame({
                'date': date_range,
                'open': prices,
                'high': [p * (1 + np.random.uniform(0, 0.02)) for p in prices],
                'low': [p * (1 - np.random.uniform(0, 0.02)) for p in prices],
                'close': [p * (1 + np.random.normal(0, 0.005)) for p in prices],
                'volume': [int(np.random.uniform(1000000, 10000000)) for _ in prices]
            })
            
            # 计算一些技术指标
            data['sma_20'] = data['close'].rolling(window=20).mean()
            data['sma_50'] = data['close'].rolling(window=50).mean()
            data['rsi'] = self._calculate_rsi(data['close'], 14)
            data['volatility'] = data['close'].rolling(window=20).std()
            
            logger.info(f"生成了 {symbol} 的历史价格数据, 长度: {len(data)}")
            return data
            
        except Exception as e:
            logger.error(f"获取 {symbol} 历史数据失败: {e}")
            return pd.DataFrame()
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """
        计算RSI
        
        Args:
            prices: 价格序列
            window: 窗口大小
            
        Returns:
            RSI序列
        """
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.rolling(window=window).mean()
        avg_loss = loss.rolling(window=window).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _simulate_option_prices(self, data: pd.DataFrame, days_to_expiry: int, option_type: str, strike_offset: float = 0.0) -> pd.DataFrame:
        """
        模拟期权价格
        
        Args:
            data: 基础价格数据
            days_to_expiry: 到期日距离
            option_type: 期权类型 ('call' 或 'put')
            strike_offset: 行权价格相对当前价格的偏移比例
            
        Returns:
            期权价格数据框
        """
        try:
            # 复制原始数据
            option_data = data.copy()
            
            # 确保option_type是有效值
            if option_type not in ['call', 'put']:
                logger.error(f"无效的期权类型: {option_type}")
                option_type = 'call'
            
            # 计算每日行权价
            option_data['strike'] = option_data['close'] * (1 + strike_offset)
            
            # 模拟波动率 (实际情况下应该使用市场的隐含波动率)
            option_data['implied_volatility'] = 0.3 + option_data['volatility'] / option_data['close']
            
            # 简单的BS模型计算
            for idx, row in option_data.iterrows():
                # 剩余天数 (随着时间推移减少)
                days_left = max(1, days_to_expiry - option_data.index.get_loc(idx))
                t = days_left / 365.0
                
                # 价格差异
                price_diff = row['close'] - row['strike']
                
                if option_type == 'call':
                    # 简化的看涨期权定价
                    intrinsic = max(0, price_diff)
                    time_value = row['close'] * row['implied_volatility'] * np.sqrt(t)
                    option_data.loc[idx, 'option_price'] = intrinsic + time_value
                else:
                    # 简化的看跌期权定价
                    intrinsic = max(0, -price_diff)
                    time_value = row['close'] * row['implied_volatility'] * np.sqrt(t)
                    option_data.loc[idx, 'option_price'] = intrinsic + time_value
            
            logger.info(f"模拟了 {option_type} 期权价格, 到期天数: {days_to_expiry}")
            return option_data
            
        except Exception as e:
            logger.error(f"模拟期权价格失败: {e}")
            return pd.DataFrame()
    
    def backtest(self, strategy_file: str, params: Dict = None) -> Dict:
        """
        回测期权策略
        
        Args:
            strategy_file: 策略文件路径
            params: 回测参数
            
        Returns:
            回测结果
        """
        # 合并参数
        backtest_params = {**self.backtest_params, **(params or {})}
        
        try:
            # 加载策略
            strategy_class = self._load_strategy(strategy_file)
            if not strategy_class:
                return {"success": False, "error": "加载策略失败"}
            
            # 提取策略品种
            strategy_instance = strategy_class()
            symbol = strategy_instance.symbol
            
            # 获取历史数据
            data = self._get_historical_data(
                symbol,
                backtest_params["data_start"],
                backtest_params["data_end"]
            )
            
            if data.empty:
                return {"success": False, "error": "无法获取历史数据"}
            
            # 运行策略
            logger.info(f"开始回测 {os.path.basename(strategy_file)} 策略")
            start_time = time.time()
            
            # 调用策略的run方法
            backtest_result = strategy_instance.run(data, backtest_params["initial_capital"])
            
            # 添加性能统计
            equity_curve = backtest_result.get("equity_curve", [])
            trades = backtest_result.get("trades", [])
            
            if equity_curve and len(equity_curve) > 0:
                # 计算回测性能指标
                returns = pd.Series(equity_curve).pct_change().dropna()
                total_return = (equity_curve[-1] / equity_curve[0]) - 1
                sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
                
                # 计算最大回撤
                peak = pd.Series(equity_curve).cummax()
                drawdown = pd.Series(equity_curve) / peak - 1
                max_drawdown = drawdown.min()
                
                # 计算胜率
                if trades:
                    winning_trades = sum(1 for trade in trades if trade.get("pnl", 0) > 0)
                    win_rate = winning_trades / len(trades)
                else:
                    win_rate = 0
                
                # 更新回测结果
                backtest_result.update({
                    "success": True,
                    "total_return": total_return,
                    "sharpe_ratio": sharpe_ratio,
                    "max_drawdown": max_drawdown,
                    "win_rate": win_rate,
                    "total_trades": len(trades),
                    "runtime": time.time() - start_time
                })
                
                # 生成并保存回测报告
                self._generate_backtest_report(strategy_file, backtest_result, data)
                
                logger.info(f"回测完成: 总回报率 {total_return:.2%}, 夏普比率 {sharpe_ratio:.2f}, 最大回撤 {max_drawdown:.2%}")
                return backtest_result
            else:
                logger.warning(f"策略未返回有效的回测结果")
                return {"success": False, "error": "策略未返回有效结果"}
                
        except Exception as e:
            logger.error(f"回测失败: {e}")
            return {"success": False, "error": str(e)}
    
    def _generate_backtest_report(self, strategy_file: str, result: Dict, data: pd.DataFrame) -> str:
        """
        生成回测报告
        
        Args:
            strategy_file: 策略文件路径
            result: 回测结果
            data: 原始市场数据
            
        Returns:
            报告文件路径
        """
        try:
            strategy_name = os.path.basename(strategy_file).replace(".py", "")
            
            # 创建图表
            plt.figure(figsize=(12, 8))
            
            # 绘制权益曲线
            equity_curve = result.get("equity_curve", [])
            if equity_curve:
                ax1 = plt.subplot(2, 1, 1)
                ax1.plot(equity_curve, 'b-', label='Equity Curve')
                ax1.set_title(f"Strategy Backtest: {strategy_name}")
                ax1.set_ylabel('Equity')
                ax1.legend()
                ax1.grid(True)
            
            # 绘制标的价格和交易点位
            trades = result.get("trades", [])
            if trades and not data.empty:
                ax2 = plt.subplot(2, 1, 2)
                ax2.plot(data['close'].values, 'k-', label='Price')
                
                # 标记买入和卖出点
                buy_indices = []
                sell_indices = []
                buy_prices = []
                sell_prices = []
                
                for trade in trades:
                    entry_date = trade.get("entry_date")
                    exit_date = trade.get("exit_date")
                    
                    if entry_date and entry_date in data.index:
                        idx = data.index.get_loc(entry_date)
                        buy_indices.append(idx)
                        buy_prices.append(data.iloc[idx]['close'])
                    
                    if exit_date and exit_date in data.index:
                        idx = data.index.get_loc(exit_date)
                        sell_indices.append(idx)
                        sell_prices.append(data.iloc[idx]['close'])
                
                if buy_indices:
                    ax2.scatter(buy_indices, buy_prices, color='g', marker='^', label='Buy')
                if sell_indices:
                    ax2.scatter(sell_indices, sell_prices, color='r', marker='v', label='Sell')
                
                ax2.set_ylabel('Price')
                ax2.set_xlabel('Trading Days')
                ax2.legend()
                ax2.grid(True)
            
            # 添加性能指标
            performance_text = f"""
            Total Return: {result.get('total_return', 0):.2%}
            Sharpe Ratio: {result.get('sharpe_ratio', 0):.2f}
            Max Drawdown: {result.get('max_drawdown', 0):.2%}
            Win Rate: {result.get('win_rate', 0):.2%}
            Total Trades: {result.get('total_trades', 0)}
            """
            plt.figtext(0.15, 0.01, performance_text, ha='left')
            
            # 保存图表
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            report_file = os.path.join(self.results_dir, f"{strategy_name}_backtest_{timestamp}.png")
            plt.savefig(report_file, dpi=100, bbox_inches='tight')
            plt.close()
            
            # 保存结果JSON
            result_file = os.path.join(self.results_dir, f"{strategy_name}_result_{timestamp}.json")
            with open(result_file, "w", encoding="utf-8") as f:
                # 转换不可序列化的对象
                serializable_result = {}
                for key, value in result.items():
                    if key == 'equity_curve':
                        serializable_result[key] = [float(v) for v in value]
                    elif key == 'trades':
                        serializable_result[key] = []
                        for trade in value:
                            serializable_trade = {}
                            for k, v in trade.items():
                                if isinstance(v, (datetime.date, datetime.datetime)):
                                    serializable_trade[k] = v.isoformat()
                                else:
                                    serializable_trade[k] = v
                            serializable_result[key].append(serializable_trade)
                    else:
                        serializable_result[key] = value
                
                json.dump(serializable_result, f, indent=2)
            
            logger.info(f"已生成回测报告: {report_file}")
            return report_file
            
        except Exception as e:
            logger.error(f"生成回测报告失败: {e}")
            return ""
    
    def batch_backtest(self, strategy_files: List[str], params: Dict = None) -> Dict[str, Dict]:
        """
        批量回测多个策略
        
        Args:
            strategy_files: 策略文件列表
            params: 回测参数
            
        Returns:
            策略与回测结果字典
        """
        results = {}
        
        for strategy_file in strategy_files:
            try:
                logger.info(f"开始回测策略: {strategy_file}")
                result = self.backtest(strategy_file, params)
                results[strategy_file] = result
            except Exception as e:
                logger.error(f"回测策略 {strategy_file} 失败: {e}")
                results[strategy_file] = {"success": False, "error": str(e)}
        
        return results
    
    def find_best_strategies(self, backtest_results: Dict[str, Dict], min_trades: int = 5) -> List[Tuple[str, Dict]]:
        """
        根据回测结果找出最佳策略
        
        Args:
            backtest_results: 回测结果字典
            min_trades: 最小交易次数
            
        Returns:
            策略文件和结果的元组列表，按表现排序
        """
        valid_results = []
        
        for strategy_file, result in backtest_results.items():
            if result.get("success", False) and result.get("total_trades", 0) >= min_trades:
                valid_results.append((strategy_file, result))
        
        # 按夏普比率排序
        sorted_results = sorted(valid_results, key=lambda x: x[1].get("sharpe_ratio", -999), reverse=True)
        
        return sorted_results
    
    def find_all_strategies(self, symbol: str = None) -> List[str]:
        """
        查找所有可用的策略文件
        
        Args:
            symbol: 如果提供，则只返回特定标的的策略
            
        Returns:
            策略文件路径列表
        """
        if symbol:
            pattern = os.path.join(self.strategies_dir, f"{symbol}*.py")
        else:
            pattern = os.path.join(self.strategies_dir, "*.py")
        
        strategies = glob.glob(pattern)
        
        # 排除base_strategy.py
        strategies = [s for s in strategies if "base_strategy" not in s]
        
        return strategies

# 直接运行时的示例用法
if __name__ == "__main__":
    # 确保日志目录存在
    os.makedirs("logs", exist_ok=True)
    
    # 创建回测引擎
    backtester = OptionBacktester()
    
    # 查找SPY策略
    spy_strategies = backtester.find_all_strategies("SPY")
    
    if spy_strategies:
        # 批量回测
        results = backtester.batch_backtest(spy_strategies)
        
        # 找出最佳策略
        best_strategies = backtester.find_best_strategies(results)
        
        print("回测完成，最佳策略:")
        for i, (strategy_file, result) in enumerate(best_strategies[:3], 1):
            print(f"{i}. {os.path.basename(strategy_file)}")
            print(f"   总回报率: {result.get('total_return', 0):.2%}")
            print(f"   夏普比率: {result.get('sharpe_ratio', 0):.2f}")
            print(f"   最大回撤: {result.get('max_drawdown', 0):.2%}")
            print(f"   胜率: {result.get('win_rate', 0):.2%}")
            print("")
    else:
        print("未找到SPY策略文件") 