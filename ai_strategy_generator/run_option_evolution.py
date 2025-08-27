#!/usr/bin/env python
"""
Option策略演化系统 - 主控制器
实现AI驱动的期权策略生成、回测、评估和部署全流程
"""

import os
import sys
import json
import logging
import argparse
import datetime
import time
from typing import Dict, List, Optional, Any

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入子模块
try:
    from ai_strategy_generator.option_strategy_prompt_engine import OptionStrategyPromptEngine
    from ai_strategy_generator.option_backtester import OptionBacktester  
    from ai_strategy_generator.option_strategy_evaluator import OptionStrategyEvaluator
    from ai_strategy_generator.option_strategy_deployer import OptionStrategyDeployer
except ImportError as e:
    print(f"错误: 无法导入策略演化子模块: {e}")
    print("请确保所有必要的模块都存在")
    sys.exit(1)

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/option_evolution.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OptionEvolution:
    """
    期权策略演化系统
    集成策略生成、回测、评估和部署的完整流程
    """
    
    def __init__(self, config_path: str = None, notifier = None):
        """
        初始化策略演化系统
        
        Args:
            config_path: 配置文件路径
            notifier: 消息通知器
        """
        # 加载配置
        self.config_path = config_path or os.path.join("config", "warmachine_community_config.json")
        self.config = self._load_config()
        
        # 通知器
        self.notifier = notifier
        
        # 创建必要的目录
        os.makedirs("logs", exist_ok=True)
        os.makedirs("strategies", exist_ok=True)
        os.makedirs("results", exist_ok=True)
        os.makedirs(os.path.join("results", "backtests"), exist_ok=True)
        os.makedirs(os.path.join("results", "evaluations"), exist_ok=True)
        os.makedirs("production_strategies", exist_ok=True)
        
        # 初始化组件
        self.prompt_engine = OptionStrategyPromptEngine(config_path)
        self.backtester = OptionBacktester(config_path)
        self.evaluator = OptionStrategyEvaluator(config_path)
        self.deployer = OptionStrategyDeployer(config_path, notifier)
        
        # 进化参数
        self.evolution_params = self.config.get("evolution_params", {
            "strategies_per_symbol": 3,  # 每个标的生成的策略数量
            "evaluation_cycle": 1,       # 评估周期（天）
            "deploy_top_n": 2,           # 每个标的部署的最佳策略数量
            "auto_deploy": True          # 是否自动部署
        })
        
        logger.info("期权策略演化系统初始化完成")
    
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
    
    def _send_notification(self, message: str, image_path: str = None, with_voice: bool = False):
        """
        发送通知
        
        Args:
            message: 消息内容
            image_path: 图片路径
            with_voice: 是否使用语音
        """
        if self.notifier:
            try:
                self.notifier.send_message(message, image_path=image_path)
                if with_voice and hasattr(self.notifier, 'broadcast'):
                    # 如果通知器支持语音，使用语音播报
                    self.notifier.broadcast(message, with_voice=True)
                logger.info("已发送通知")
            except Exception as e:
                logger.error(f"发送通知失败: {e}")
        else:
            logger.info(f"模拟发送通知: {message}")
    
    def evolve(self, symbols: List[str] = None, force_deploy: bool = None) -> Dict:
        """
        执行完整的策略演化流程
        
        Args:
            symbols: 要演化的标的列表，若不提供则使用配置中的默认列表
            force_deploy: 是否强制部署，若不提供则使用配置值
            
        Returns:
            演化结果
        """
        start_time = time.time()
        
        # 确定要演化的标的
        if not symbols:
            symbols = self.config.get("symbols", ["SPY", "QQQ", "TSLA", "ETH-USD"])
        
        # 确定是否自动部署
        auto_deploy = force_deploy if force_deploy is not None else self.evolution_params.get("auto_deploy", True)
        
        logger.info(f"开始对 {', '.join(symbols)} 进行策略演化")
        
        try:
            # 1. 策略生成阶段
            logger.info("===== 阶段1: 策略生成 =====")
            generation_result = self._generate_strategies(symbols)
            
            if not generation_result.get("success", False):
                logger.error("策略生成失败，终止演化流程")
                return generation_result
            
            all_strategies = generation_result.get("strategies", {})
            total_generated = sum(len(strategies) for strategies in all_strategies.values())
            
            logger.info(f"成功为 {len(all_strategies)} 个标的生成了 {total_generated} 个策略")
            
            # 2. 策略回测阶段
            logger.info("===== 阶段2: 策略回测 =====")
            backtest_result = self._backtest_strategies(all_strategies)
            
            if not backtest_result.get("success", False):
                logger.error("策略回测失败，终止演化流程")
                return backtest_result
            
            # 3. 策略评估阶段
            logger.info("===== 阶段3: 策略评估 =====")
            evaluation_result = self._evaluate_strategies(backtest_result.get("results", {}))
            
            if not evaluation_result.get("success", False):
                logger.error("策略评估失败，终止演化流程")
                return evaluation_result
            
            # 4. 策略部署阶段
            if auto_deploy:
                logger.info("===== 阶段4: 策略部署 =====")
                deployment_result = self._deploy_strategies(symbols)
                
                if not deployment_result.get("success", False):
                    logger.error("策略部署失败")
                else:
                    logger.info(f"成功部署了 {len(deployment_result.get('deployed', []))} 个策略")
            else:
                logger.info("自动部署已禁用，跳过部署阶段")
                deployment_result = {"success": True, "message": "自动部署已禁用"}
            
            # 5. 生成总结报告
            runtime = time.time() - start_time
            summary = self._generate_summary(
                symbols, 
                generation_result, 
                backtest_result, 
                evaluation_result, 
                deployment_result, 
                runtime
            )
            
            # 6. 发送结果通知
            self._send_summary_notification(summary)
            
            return {
                "success": True,
                "generation": generation_result,
                "backtest": backtest_result,
                "evaluation": evaluation_result,
                "deployment": deployment_result,
                "summary": summary,
                "runtime": runtime
            }
            
        except Exception as e:
            logger.error(f"策略演化过程中发生错误: {e}")
            return {
                "success": False,
                "error": str(e),
                "runtime": time.time() - start_time
            }
    
    def _generate_strategies(self, symbols: List[str]) -> Dict:
        """
        为指定标的生成策略
        
        Args:
            symbols: 标的列表
            
        Returns:
            生成结果
        """
        try:
            # 每个标的生成的策略数量
            strategies_per_symbol = self.evolution_params.get("strategies_per_symbol", 3)
            
            # 批量生成策略
            results = self.prompt_engine.batch_generate_strategies(symbols, strategies_per_symbol)
            
            if not results:
                logger.error("策略生成失败，未返回任何策略")
                return {"success": False, "error": "策略生成失败"}
            
            return {"success": True, "strategies": results}
            
        except Exception as e:
            logger.error(f"生成策略失败: {e}")
            return {"success": False, "error": str(e)}
    
    def _backtest_strategies(self, symbol_strategies: Dict[str, List[str]]) -> Dict:
        """
        回测生成的策略
        
        Args:
            symbol_strategies: 标的与策略文件的字典
            
        Returns:
            回测结果
        """
        try:
            # 整理所有需要回测的策略
            all_strategies = []
            for strategies in symbol_strategies.values():
                all_strategies.extend(strategies)
            
            if not all_strategies:
                logger.error("没有找到需要回测的策略")
                return {"success": False, "error": "没有找到策略"}
            
            # 批量回测
            results = self.backtester.batch_backtest(all_strategies)
            
            if not results:
                logger.error("策略回测失败，未返回任何结果")
                return {"success": False, "error": "策略回测失败"}
            
            # 统计成功回测的数量
            successful = sum(1 for result in results.values() if result.get("success", False))
            
            logger.info(f"完成回测: {successful}/{len(all_strategies)} 个策略成功")
            
            return {"success": True, "results": results, "successful": successful, "total": len(all_strategies)}
            
        except Exception as e:
            logger.error(f"回测策略失败: {e}")
            return {"success": False, "error": str(e)}
    
    def _evaluate_strategies(self, backtest_results: Dict[str, Dict]) -> Dict:
        """
        评估回测后的策略
        
        Args:
            backtest_results: 回测结果
            
        Returns:
            评估结果
        """
        try:
            if not backtest_results:
                logger.error("没有回测结果可供评估")
                return {"success": False, "error": "没有回测结果"}
            
            # 评估策略
            evaluated_strategies = self.evaluator.evaluate_strategies(backtest_results)
            
            if not evaluated_strategies:
                logger.error("评估策略失败，未返回任何评估结果")
                return {"success": False, "error": "评估策略失败"}
            
            # 获取评估后的最佳策略（按标的分组）
            best_by_symbol = {}
            for strategy_file, result, score in evaluated_strategies:
                # 从文件名提取标的
                file_name = os.path.basename(strategy_file)
                
                for symbol in self.config.get("symbols", ["SPY", "QQQ", "TSLA", "ETH-USD"]):
                    if symbol.upper() in file_name.upper():
                        if symbol not in best_by_symbol:
                            best_by_symbol[symbol] = []
                        best_by_symbol[symbol].append((strategy_file, result, score))
                        break
            
            # 为每个标的保存最佳策略
            top_n = self.evolution_params.get("deploy_top_n", 2)
            best_strategies = {}
            
            for symbol, strategies in best_by_symbol.items():
                # 保存该标的的最佳策略
                saved = self.evaluator.save_best_strategies(strategies, top_n, symbol)
                best_strategies[symbol] = saved
            
            # 生成评估报告
            report_file = self.evaluator.generate_evaluation_report(evaluated_strategies)
            
            return {
                "success": True, 
                "evaluated": evaluated_strategies, 
                "best_strategies": best_strategies,
                "report_file": report_file
            }
            
        except Exception as e:
            logger.error(f"评估策略失败: {e}")
            return {"success": False, "error": str(e)}
    
    def _deploy_strategies(self, symbols: List[str]) -> Dict:
        """
        部署最佳策略
        
        Args:
            symbols: 标的列表
            
        Returns:
            部署结果
        """
        try:
            # 获取部署数量
            deploy_top_n = self.evolution_params.get("deploy_top_n", 2)
            
            # 清理现有部署
            self.deployer.clean_production_directory()
            
            # 部署最佳策略
            results = {}
            for symbol in symbols:
                result = self.deployer.deploy_best_strategies(symbol, deploy_top_n)
                results[symbol] = result
            
            # 统计部署结果
            all_deployed = []
            for result in results.values():
                if result.get("success", False):
                    all_deployed.extend(result.get("deployed", []))
            
            return {"success": True, "results": results, "deployed": all_deployed}
            
        except Exception as e:
            logger.error(f"部署策略失败: {e}")
            return {"success": False, "error": str(e)}
    
    def _generate_summary(self, 
                         symbols: List[str],
                         generation_result: Dict,
                         backtest_result: Dict,
                         evaluation_result: Dict,
                         deployment_result: Dict,
                         runtime: float) -> Dict:
        """
        生成演化过程总结
        
        Args:
            symbols: 标的列表
            generation_result: 生成结果
            backtest_result: 回测结果
            evaluation_result: 评估结果
            deployment_result: 部署结果
            runtime: 运行时间
            
        Returns:
            总结字典
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 计算统计数据
        all_strategies = generation_result.get("strategies", {})
        total_generated = sum(len(strategies) for strategies in all_strategies.values())
        
        total_backtest = backtest_result.get("total", 0)
        successful_backtest = backtest_result.get("successful", 0)
        
        evaluated_strategies = evaluation_result.get("evaluated", [])
        total_evaluated = len(evaluated_strategies)
        
        deployed_strategies = deployment_result.get("deployed", [])
        total_deployed = len(deployed_strategies)
        
        # 组装总结
        summary = {
            "timestamp": timestamp,
            "symbols": symbols,
            "statistics": {
                "total_generated": total_generated,
                "total_backtest": total_backtest,
                "successful_backtest": successful_backtest,
                "total_evaluated": total_evaluated,
                "total_deployed": total_deployed,
                "runtime_seconds": runtime,
                "runtime_formatted": f"{int(runtime // 3600):02d}:{int((runtime % 3600) // 60):02d}:{int(runtime % 60):02d}"
            },
            "best_strategies": {}
        }
        
        # 记录每个标的的最佳策略
        if evaluated_strategies:
            for symbol in symbols:
                symbol_strategies = []
                for strategy_file, result, score in evaluated_strategies:
                    if symbol.upper() in os.path.basename(strategy_file).upper():
                        symbol_strategies.append({
                            "file": strategy_file,
                            "score": score,
                            "total_return": result.get("total_return", 0),
                            "sharpe_ratio": result.get("sharpe_ratio", 0),
                            "win_rate": result.get("win_rate", 0),
                            "max_drawdown": result.get("max_drawdown", 0)
                        })
                
                if symbol_strategies:
                    # 只保留最佳的几个策略
                    summary["best_strategies"][symbol] = symbol_strategies[:self.evolution_params.get("deploy_top_n", 2)]
        
        # 保存总结文件
        summary_file = os.path.join("results", f"evolution_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        try:
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            logger.info(f"策略演化总结已保存到: {summary_file}")
            summary["summary_file"] = summary_file
        except Exception as e:
            logger.error(f"保存总结文件失败: {e}")
        
        return summary
    
    def _send_summary_notification(self, summary: Dict):
        """
        发送演化总结通知
        
        Args:
            summary: 演化总结
        """
        if not self.notifier:
            logger.info("通知器未配置，跳过发送通知")
            return
        
        try:
            # 提取信息
            timestamp = summary.get("timestamp", "")
            symbols = summary.get("symbols", [])
            stats = summary.get("statistics", {})
            best_strategies = summary.get("best_strategies", {})
            
            # 生成消息
            message = f"""🧠 **期权策略演化完成**

⏰ 完成时间: {timestamp}

📊 **演化统计**
📈 标的: {', '.join(symbols)}
🔬 生成策略: {stats.get('total_generated', 0)}
🧪 回测成功: {stats.get('successful_backtest', 0)}/{stats.get('total_backtest', 0)}
🏆 评估通过: {stats.get('total_evaluated', 0)}
🚀 部署数量: {stats.get('total_deployed', 0)}
⏱️ 总耗时: {stats.get('runtime_formatted', '')}

🏆 **最佳策略**
"""
            
            # 添加每个标的的最佳策略
            for symbol, strategies in best_strategies.items():
                message += f"\n**{symbol}** 最佳策略:\n"
                for i, strategy in enumerate(strategies, 1):
                    file_name = os.path.basename(strategy.get("file", ""))
                    score = strategy.get("score", 0)
                    total_return = strategy.get("total_return", 0)
                    sharpe = strategy.get("sharpe_ratio", 0)
                    
                    message += f"{i}. {file_name} (得分: {score:.2f}, 回报率: {total_return:.2%}, 夏普比率: {sharpe:.2f})\n"
            
            # 添加footer
            message += f"\n最佳策略已自动部署到生产环境，将开始监控市场行情并在满足条件时发出交易信号。"
            
            # 发送通知
            self._send_notification(message, with_voice=True)
            
        except Exception as e:
            logger.error(f"发送总结通知失败: {e}")
    
    def run_scheduled(self, symbols: List[str] = None, interval_hours: int = 24):
        """
        按计划定期运行策略演化
        
        Args:
            symbols: 要演化的标的列表，若不提供则使用配置中的默认列表
            interval_hours: 定期运行的间隔小时数，默认24小时
        """
        logger.info(f"开始按计划运行策略演化，间隔: {interval_hours}小时")
        
        if not symbols:
            symbols = self.config.get("symbols", ["SPY", "QQQ", "TSLA", "ETH-USD"])
        
        try:
            while True:
                # 运行一次演化
                start_time = time.time()
                logger.info(f"开始定期演化，标的: {', '.join(symbols)}")
                
                try:
                    self.evolve(symbols)
                except Exception as e:
                    logger.error(f"定期演化过程中发生错误: {e}")
                
                # 计算下次运行时间
                elapsed = time.time() - start_time
                sleep_time = max(0, interval_hours * 3600 - elapsed)
                
                next_run = datetime.datetime.now() + datetime.timedelta(seconds=sleep_time)
                logger.info(f"本次演化完成，下次运行时间: {next_run.strftime('%Y-%m-%d %H:%M:%S')}")
                
                # 睡眠到下次运行时间
                time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            logger.info("收到中断信号，停止定期演化")
        except Exception as e:
            logger.error(f"定期演化调度器出错: {e}")

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="期权策略演化系统")
    parser.add_argument("--symbols", "-s", type=str, help="要演化的标的，用逗号分隔")
    parser.add_argument("--config", "-c", type=str, help="配置文件路径")
    parser.add_argument("--force-deploy", "-d", action="store_true", help="强制部署")
    parser.add_argument("--schedule", "-r", type=int, help="定期运行的间隔小时数")
    args = parser.parse_args()
    
    # 设置标的
    symbols = None
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]

    try:
        # 创建模拟通知器
        class MockNotifier:
            def send_message(self, message, image_path=None):
                print("\n==== MOCK NOTIFICATION ====")
                print(message)
                if image_path:
                    print(f"附图: {image_path}")
                print("========================\n")
            
            def broadcast(self, message, with_voice=False):
                print("\n==== MOCK BROADCAST ====")
                print(message)
                if with_voice:
                    print("[With Voice]")
                print("=====================\n")
        
        # 创建演化系统
        evolution = OptionEvolution(args.config, MockNotifier())
        
        # 定期运行或单次运行
        if args.schedule:
            evolution.run_scheduled(symbols, args.schedule)
        else:
            result = evolution.evolve(symbols, args.force_deploy)
            
            if result.get("success", False):
                print("策略演化成功完成")
                
                stats = result.get("summary", {}).get("statistics", {})
                print(f"生成策略: {stats.get('total_generated', 0)}")
                print(f"回测成功: {stats.get('successful_backtest', 0)}/{stats.get('total_backtest', 0)}")
                print(f"评估通过: {stats.get('total_evaluated', 0)}")
                print(f"部署数量: {stats.get('total_deployed', 0)}")
                print(f"总耗时: {stats.get('runtime_formatted', '')}")
            else:
                print(f"策略演化失败: {result.get('error', '未知错误')}")
                
    except KeyboardInterrupt:
        print("收到中断信号，停止演化")
    except Exception as e:
        print(f"运行期权策略演化系统出错: {e}")

if __name__ == "__main__":
    main() 