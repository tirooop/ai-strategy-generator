#!/usr/bin/env python
"""
OptionStrategyDeployer - 策略部署器
用于将评估后的最佳期权策略部署到实盘监控系统
"""

import os
import sys
import json
import logging
import datetime
import shutil
import glob
from typing import Dict, List, Optional, Any, Union, Tuple

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入社区通知器
try:
    from utils.ai_router import AIRouterSync
except ImportError as e:
    print(f"警告: 无法导入AI路由器: {e}")

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/option_strategy_deployer.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OptionStrategyDeployer:
    """
    期权策略部署器
    用于将评估后的最佳策略部署到实盘监控系统
    """
    
    def __init__(self, config_path: str = None, notifier = None):
        """
        初始化策略部署器
        
        Args:
            config_path: 配置文件路径
            notifier: 消息通知器
        """
        # 加载配置
        self.config_path = config_path or os.path.join("config", "warmachine_community_config.json")
        self.config = self._load_config()
        
        # 通知器
        self.notifier = notifier
        
        # 目录配置
        self.strategies_dir = self.config.get("strategies_dir", "strategies")
        self.best_strategies_dir = os.path.join(self.strategies_dir, "best")
        self.production_dir = self.config.get("production_dir", "production_strategies")
        self.archive_dir = os.path.join(self.production_dir, "archive")
        
        # 创建必要的目录
        os.makedirs(self.production_dir, exist_ok=True)
        os.makedirs(self.archive_dir, exist_ok=True)
        
        # 部署配置
        self.deploy_config = self.config.get("deploy_config", {
            "auto_deploy": True,  # 是否自动部署
            "max_strategies_per_symbol": 2,  # 每个标的最多部署多少个策略
            "symbols": ["SPY", "QQQ", "TSLA", "ETH-USD"],  # 支持的标的
            "notification": True  # 是否发送通知
        })
        
        # 初始化AI路由器
        try:
            self.ai_router = AIRouterSync(self.config.get("ai", {}))
        except:
            self.ai_router = None
            logger.warning("无法初始化AI路由器")
        
        logger.info("期权策略部署器初始化完成")
    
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
    
    def find_best_strategies(self, symbol: str = None) -> List[str]:
        """
        查找最佳策略文件
        
        Args:
            symbol: 如果提供，则只返回该标的的策略
            
        Returns:
            策略文件路径列表，按得分排序
        """
        if symbol:
            pattern = os.path.join(self.best_strategies_dir, f"best_*{symbol.upper()}*.py")
        else:
            pattern = os.path.join(self.best_strategies_dir, "best_*.py")
        
        strategy_files = glob.glob(pattern)
        
        # 按分数排序（从文件名提取分数）
        def extract_score(file_path):
            try:
                file_name = os.path.basename(file_path)
                score_str = file_name.split("_")[1]
                return float(score_str.replace("_", "."))
            except:
                return 0.0
        
        sorted_strategies = sorted(strategy_files, key=extract_score, reverse=True)
        
        return sorted_strategies
    
    def get_current_production_strategies(self, symbol: str = None) -> List[str]:
        """
        获取当前生产环境中的策略
        
        Args:
            symbol: 如果提供，则只返回该标的的策略
            
        Returns:
            生产环境中的策略文件路径列表
        """
        if symbol:
            pattern = os.path.join(self.production_dir, f"*{symbol.upper()}*.py")
        else:
            pattern = os.path.join(self.production_dir, "*.py")
        
        return glob.glob(pattern)
    
    def archive_strategy(self, strategy_file: str) -> bool:
        """
        归档策略文件
        
        Args:
            strategy_file: 策略文件路径
            
        Returns:
            是否成功归档
        """
        try:
            file_name = os.path.basename(strategy_file)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_file = os.path.join(self.archive_dir, f"{timestamp}_{file_name}")
            
            # 复制文件到归档目录
            shutil.copy2(strategy_file, archive_file)
            
            # 删除原文件
            os.remove(strategy_file)
            
            logger.info(f"归档策略: {strategy_file} -> {archive_file}")
            return True
        except Exception as e:
            logger.error(f"归档策略 {strategy_file} 失败: {e}")
            return False
    
    def deploy_strategy(self, strategy_file: str, replace_existing: bool = False) -> bool:
        """
        部署单个策略到生产环境
        
        Args:
            strategy_file: 策略文件路径
            replace_existing: 如果存在同名文件，是否替换
            
        Returns:
            是否成功部署
        """
        try:
            file_name = os.path.basename(strategy_file)
            
            # 从文件名中提取标的
            symbol = None
            for s in self.deploy_config.get("symbols", []):
                if s.upper() in file_name.upper():
                    symbol = s.upper()
                    break
            
            if not symbol:
                logger.warning(f"无法从文件名 {file_name} 中提取标的")
                return False
            
            # 清理文件名，移除"best_0_90_"等前缀
            clean_name = file_name
            if clean_name.startswith("best_"):
                parts = clean_name.split("_", 2)
                if len(parts) >= 3:
                    clean_name = parts[2]
            
            # 处理目标文件
            target_file = os.path.join(self.production_dir, clean_name)
            
            # 检查是否存在同名文件
            if os.path.exists(target_file):
                if replace_existing:
                    # 归档现有文件
                    self.archive_strategy(target_file)
                else:
                    logger.warning(f"目标文件 {target_file} 已存在，跳过部署")
                    return False
            
            # 复制策略文件到生产目录
            shutil.copy2(strategy_file, target_file)
            logger.info(f"已部署策略: {strategy_file} -> {target_file}")
            
            # 确保文件拥有运行权限
            os.chmod(target_file, 0o755)
            
            return True
        except Exception as e:
            logger.error(f"部署策略 {strategy_file} 失败: {e}")
            return False
    
    def deploy_best_strategies(self, symbol: str = None, count: int = None) -> Dict:
        """
        部署最佳策略到生产环境
        
        Args:
            symbol: 如果提供，则只部署该标的的策略
            count: 每个标的部署的策略数量，如果不提供则使用配置值
            
        Returns:
            部署结果
        """
        deployed = []
        skipped = []
        errors = []
        
        try:
            # 确定部署数量
            max_count = count or self.deploy_config.get("max_strategies_per_symbol", 2)
            
            # 如果指定了symbol，只部署该标的的策略
            if symbol:
                symbols = [symbol]
            else:
                symbols = self.deploy_config.get("symbols", [])
            
            for sym in symbols:
                # 获取当前标的的最佳策略
                best_strategies = self.find_best_strategies(sym)
                
                # 获取当前生产环境中该标的的策略
                current_strategies = self.get_current_production_strategies(sym)
                
                # 如果生产环境中已有策略，归档它们
                for strategy in current_strategies:
                    self.archive_strategy(strategy)
                
                # 部署新策略，限制数量
                count_deployed = 0
                for strategy in best_strategies:
                    if count_deployed >= max_count:
                        skipped.append(strategy)
                        continue
                    
                    success = self.deploy_strategy(strategy, True)
                    if success:
                        deployed.append(strategy)
                        count_deployed += 1
                    else:
                        errors.append(strategy)
                
                logger.info(f"为标的 {sym} 部署了 {count_deployed} 个策略")
            
            # 发送通知
            if self.deploy_config.get("notification", True) and self.notifier and deployed:
                self._send_deployment_notification(deployed)
            
            return {
                "success": len(errors) == 0,
                "deployed": deployed,
                "skipped": skipped,
                "errors": errors
            }
        except Exception as e:
            logger.error(f"部署最佳策略失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "deployed": deployed,
                "skipped": skipped,
                "errors": errors
            }
    
    def _send_deployment_notification(self, deployed_strategies: List[str]):
        """
        发送策略部署通知
        
        Args:
            deployed_strategies: 已部署的策略列表
        """
        try:
            if not self.notifier:
                logger.warning("通知器未配置，无法发送部署通知")
                return
            
            # 按标的分组策略
            strategies_by_symbol = {}
            for strategy in deployed_strategies:
                file_name = os.path.basename(strategy)
                
                # 提取标的
                symbol = None
                for s in self.deploy_config.get("symbols", []):
                    if s.upper() in file_name.upper():
                        symbol = s.upper()
                        break
                
                if not symbol:
                    continue
                
                if symbol not in strategies_by_symbol:
                    strategies_by_symbol[symbol] = []
                
                strategies_by_symbol[symbol].append(file_name)
            
            # 生成通知消息
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            message = f"🚀 **新策略部署通知**\n\n时间: {timestamp}\n\n"
            
            for symbol, strategies in strategies_by_symbol.items():
                message += f"**{symbol}** 新策略:\n"
                for i, strategy in enumerate(strategies, 1):
                    message += f"{i}. {strategy}\n"
                message += "\n"
            
            # 如果有AI路由器，生成策略简介
            if self.ai_router and len(deployed_strategies) > 0:
                # 获取第一个策略的内容
                strategy_file = deployed_strategies[0]
                strategy_content = ""
                try:
                    with open(strategy_file, "r", encoding="utf-8") as f:
                        strategy_content = f.read()
                        
                    # 生成策略简介
                    prompt = f"""
请为以下新部署的期权交易策略生成一个简短的市场简报(100字以内)，包括:

1. 该策略的基本逻辑和类型
2. 当前适合该策略的市场环境分析
3. 需要注意的关键风险点

策略代码:
{strategy_content[:1000]}...

请用简洁专业的语言输出，适合作为策略部署通知。
                    """
                    
                    ai_analysis = self.ai_router.ask(prompt)
                    if ai_analysis:
                        message += f"\n**AI分析:**\n{ai_analysis}\n"
                except Exception as e:
                    logger.error(f"生成AI分析失败: {e}")
            
            # 添加footer
            message += "\n策略已经开始自动监控市场行情，将在符合条件时生成交易信号。"
            
            # 发送通知
            self.notifier.send_message(message)
            logger.info("已发送策略部署通知")
            
        except Exception as e:
            logger.error(f"发送部署通知失败: {e}")
    
    def clean_production_directory(self) -> Dict:
        """
        清理生产目录，将所有策略归档
        
        Returns:
            清理结果
        """
        archived = []
        errors = []
        
        try:
            # 获取所有生产环境中的策略
            all_strategies = self.get_current_production_strategies()
            
            # 归档所有策略
            for strategy in all_strategies:
                success = self.archive_strategy(strategy)
                if success:
                    archived.append(strategy)
                else:
                    errors.append(strategy)
            
            logger.info(f"已归档 {len(archived)} 个策略，{len(errors)} 个失败")
            
            return {
                "success": len(errors) == 0,
                "archived": archived,
                "errors": errors
            }
        except Exception as e:
            logger.error(f"清理生产目录失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "archived": archived,
                "errors": errors
            }

# 直接运行时的示例用法
if __name__ == "__main__":
    # 确保日志目录存在
    os.makedirs("logs", exist_ok=True)
    
    # 创建模拟通知器
    class MockNotifier:
        def send_message(self, message, image_path=None):
            print("\n==== MOCK NOTIFICATION ====")
            print(message)
            if image_path:
                print(f"附图: {image_path}")
            print("========================\n")
    
    # 创建策略部署器
    deployer = OptionStrategyDeployer(notifier=MockNotifier())
    
    # 部署所有标的的最佳策略
    result = deployer.deploy_best_strategies()
    
    if result.get("success", False):
        print(f"成功部署了 {len(result.get('deployed', []))} 个策略")
        for strategy in result.get("deployed", []):
            print(f"  - {strategy}")
    else:
        print(f"部署失败: {result.get('error')}") 