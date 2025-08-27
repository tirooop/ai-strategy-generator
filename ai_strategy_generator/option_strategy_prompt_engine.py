#!/usr/bin/env python
"""
OptionStrategyPromptEngine - 期权策略AI生成引擎
使用DeepSeek/OpenAI生成新的期权交易策略
"""

import os
import sys
import json
import logging
import datetime
import random
import time
from typing import Dict, List, Optional, Any, Union

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入DeepSeek库，如果失败则使用自定义客户端
try:
    import deepseek  # 标准DeepSeek库
    USING_OFFICIAL_SDK = True
    print("使用官方DeepSeek SDK")
except ImportError:
    USING_OFFICIAL_SDK = False
    print("官方DeepSeek SDK不可用，将使用自定义HTTP客户端")
    
    # 添加utils目录到Python路径
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils"))
    
    try:
        from ai.deepseek_client import create_client
    except ImportError:
        # 如果连我们的自定义客户端也无法导入，创建一个内联版本
        import os
        import json
        import requests
        
        class DeepSeekClient:
            """简化的DeepSeek客户端实现，使用HTTP API"""
            
            def __init__(self, api_key=None):
                self.api_key = api_key or os.environ.get('DEEPSEEK_API_KEY')
                self.api_base = "https://api.deepseek.com/v1"
                
            def completion(self, prompt, model="deepseek-chat", temperature=0.7, max_tokens=2000):
                """生成文本补全"""
                if not self.api_key:
                    return {"error": "API密钥未设置，请在.env文件中设置DEEPSEEK_API_KEY"}
                    
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                
                data = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
                
                try:
                    response = requests.post(
                        f"{self.api_base}/chat/completions", 
                        headers=headers, 
                        json=data
                    )
                    return response.json()
                except Exception as e:
                    return {"error": f"API调用失败: {str(e)}"}
        
        def create_client(api_key=None):
            return DeepSeekClient(api_key)

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/option_strategy_generation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class OptionStrategyPromptEngine:
    """
    期权策略AI生成引擎
    用于生成新的期权交易策略
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化期权策略AI生成引擎
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_path = config_path or os.path.join("config", "warmachine_community_config.json")
        self.config = self._load_config()
        
        # 初始化DeepSeek客户端
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            logger.warning("未设置DEEPSEEK_API_KEY环境变量，将无法使用DeepSeek API")
        
        if USING_OFFICIAL_SDK:
            # 使用官方SDK
            self.deepseek_client = deepseek.Client(api_key=api_key)
        else:
            # 使用自定义客户端
            self.deepseek_client = create_client(api_key=api_key)
        
        # 获取AI设置
        self.ai_settings = self.config.get("ai_settings", {})
        self.temperature = self.ai_settings.get("temperature", 0.7)
        self.model = self.ai_settings.get("model", "deepseek-chat")
        
        # 策略保存目录
        self.strategies_dir = self.config.get("strategies_dir", "strategies")
        os.makedirs(self.strategies_dir, exist_ok=True)
        
        # 策略模板目录
        self.templates_dir = os.path.join(self.strategies_dir, "templates")
        os.makedirs(self.templates_dir, exist_ok=True)
        
        # 支持的策略类型
        self.strategy_types = [
            "call_selling", 
            "put_buying", 
            "iron_condor", 
            "bull_call_spread",
            "bear_put_spread",
            "straddle",
            "strangle",
            "butterfly",
            "calendar_spread"
        ]
        
        # 策略参数
        self.default_params = {
            "lookback_period": [5, 10, 15, 20, 30],  # 回溯周期
            "volatility_threshold": [0.1, 0.15, 0.2, 0.25, 0.3],  # 波动率阈值
            "profit_target": [0.1, 0.15, 0.2, 0.25, 0.3],  # 目标利润
            "stop_loss": [0.05, 0.1, 0.15, 0.2, 0.25],  # 止损
            "days_to_expiry": [7, 14, 21, 30, 45, 60]  # 到期日
        }
        
        # 加载提示模板
        self.templates = self._load_templates()
        
        logger.info("期权策略AI生成引擎初始化完成")
    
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
    
    def generate_strategy(self, symbol: str, strategy_type: str = None, market_condition: str = None) -> Optional[str]:
        """
        生成新的期权交易策略
        
        Args:
            symbol: 交易标的
            strategy_type: 策略类型，若不指定则随机选择
            market_condition: 市场条件（上涨/下跌/震荡），若不指定则由AI决定
            
        Returns:
            生成的策略文件路径，若失败则返回None
        """
        # 如果未指定策略类型，随机选择一个
        if not strategy_type:
            strategy_type = random.choice(self.strategy_types)
            
        # 生成随机参数
        params = self._generate_random_params()
        
        # 构建提示词
        prompt = self._build_strategy_prompt(symbol, strategy_type, market_condition, params)
        
        try:
            # 调用DeepSeek API
            if USING_OFFICIAL_SDK:
                # 使用官方SDK
                response = self.deepseek_client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=4000
                )
                strategy_code = response.choices[0].message.content
            else:
                # 使用自定义客户端
                response = self.deepseek_client.completion(
                    prompt=prompt,
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=4000
                )
                
                # 解析响应，处理可能的不同结构
                if isinstance(response, dict):
                    if "error" in response:
                        raise Exception(f"DeepSeek API错误: {response['error']}")
                    
                    # 尝试不同的响应结构路径
                    if "choices" in response and len(response["choices"]) > 0:
                        if "message" in response["choices"][0]:
                            strategy_code = response["choices"][0]["message"]["content"]
                        elif "text" in response["choices"][0]:
                            strategy_code = response["choices"][0]["text"]
                    elif "content" in response:
                        strategy_code = response["content"]
                    else:
                        raise Exception(f"无法从响应中提取内容: {response}")
                else:
                    strategy_code = str(response)  # 尝试将响应转换为字符串
            
            # 保存策略文件
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            strategy_name = f"{symbol}_{strategy_type}_{timestamp}"
            strategy_file = os.path.join(self.strategies_dir, f"{strategy_name}.py")
            
            with open(strategy_file, "w", encoding="utf-8") as f:
                f.write(strategy_code)
                
            logger.info(f"策略已保存到: {strategy_file}")
            return strategy_file
            
        except Exception as e:
            logger.error(f"生成策略失败: {e}")
            
            # 使用备用模板
            logger.info("使用备用策略模板...")
            backup_strategy = self._generate_backup_strategy(symbol)
            
            # 保存备用策略
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"backup_strategy_{symbol.lower()}_{timestamp}.py"
            strategy_path = os.path.join(self.strategies_dir, filename)
            
            with open(strategy_path, "w", encoding="utf-8") as f:
                f.write(backup_strategy)
            
            logger.info(f"已生成备用策略并保存到 {strategy_path}")
            return strategy_path
    
    def _generate_random_params(self) -> Dict:
        """
        生成随机策略参数
        
        Returns:
            参数字典
        """
        params = {}
        for key, values in self.default_params.items():
            params[key] = random.choice(values)
        return params
    
    def _build_strategy_prompt(self, symbol: str, strategy_type: str, market_condition: str, params: Dict) -> str:
        """
        构建策略生成提示词
        
        Args:
            symbol: 交易标的
            strategy_type: 策略类型
            market_condition: 市场条件
            params: 策略参数
            
        Returns:
            提示词
        """
        # 获取当前日期
        current_date = datetime.datetime.now().strftime("%Y-%m-%d")
        
        market_condition_text = ""
        if market_condition:
            market_condition_text = f"\n当前市场情况: {market_condition}"
        
        # 基础提示模板
        prompt = f"""
作为一个专业期权交易策略AI，请为{symbol}创建一个高质量的{strategy_type}期权交易策略。
{market_condition_text}

策略要求:
1. 使用Python编写一个可直接执行的完整策略类
2. 策略继承自基础OptionStrategy类
3. 必须包含entry_rules()和exit_rules()方法定义进出场规则
4. 使用以下参数:
   - 回溯周期: {params['lookback_period']}天
   - 波动率阈值: {params['volatility_threshold']}
   - 目标利润: {params['profit_target']}
   - 止损: {params['stop_loss']}
   - 到期日偏好: {params['days_to_expiry']}天

代码要求:
1. 请生成完整可运行的代码，包含所有必要的导入
2. 包含详细的策略说明文档字符串，描述策略逻辑和适用条件
3. 使用标准的指标库(如pandas, numpy, talib等)
4. 策略必须包含风险管理机制
5. 提供清晰的日志记录
6. 代码必须遵循PEP 8风格指南
7. 类名应为[Symbol][StrategyType]Strategy，例如"SPYCallSellingStrategy"

以下是你应该遵循的基本策略框架:

```python
#!/usr/bin/env python
'''
{symbol} {strategy_type.replace('_', ' ').title()} 策略
生成日期: {current_date}
'''

import numpy as np
import pandas as pd
import datetime
import logging
from typing import Dict, List, Tuple, Union, Optional

# 导入基础策略类
from strategies.base_strategy import OptionStrategy

class {symbol.upper()}{strategy_type.replace('_', ' ').title().replace(' ', '')}Strategy(OptionStrategy):
    '''
    {symbol} {strategy_type.replace('_', ' ').title()} 策略
    
    策略描述: [详细描述策略逻辑]
    
    适用市场条件: [描述适用的市场条件]
    
    风险管理: [描述风险管理机制]
    
    参数:
    - 回溯周期: {params['lookback_period']}天
    - 波动率阈值: {params['volatility_threshold']}
    - 目标利润: {params['profit_target']}
    - 止损: {params['stop_loss']}
    - 到期日偏好: {params['days_to_expiry']}天
    '''
    
    def __init__(self, symbol: str = '{symbol}', params: Dict = None):
        '''
        初始化策略
        
        Args:
            symbol: 交易标的
            params: 策略参数
        '''
        super().__init__(symbol, params)
        
        # 设置默认参数
        self.default_params = {{
            'lookback_period': {params['lookback_period']},
            'volatility_threshold': {params['volatility_threshold']},
            'profit_target': {params['profit_target']},
            'stop_loss': {params['stop_loss']},
            'days_to_expiry': {params['days_to_expiry']}
        }}
        
        # 使用传入的参数或默认参数
        self.params = params or self.default_params
        
        # 设置策略名称
        self.strategy_name = f'{symbol.upper()} {strategy_type.replace("_", " ").title()}'
        
        # 设置日志
        self.logger = logging.getLogger(self.strategy_name)
        
    def entry_rules(self, data: pd.DataFrame) -> bool:
        '''
        入场规则
        
        Args:
            data: 历史数据
            
        Returns:
            是否满足入场条件
        '''
        # [在这里实现你的入场逻辑]
        pass
        
    def exit_rules(self, position: Dict, current_data: pd.DataFrame) -> bool:
        '''
        出场规则
        
        Args:
            position: 当前持仓信息
            current_data: 当前市场数据
            
        Returns:
            是否满足出场条件
        '''
        # [在这里实现你的出场逻辑]
        pass
        
    def select_option_contract(self, data: pd.DataFrame) -> Dict:
        '''
        选择期权合约
        
        Args:
            data: 市场数据
            
        Returns:
            所选期权合约信息
        '''
        # [在这里实现选择期权合约的逻辑]
        pass
        
    def calculate_position_size(self, account_value: float) -> int:
        '''
        计算仓位大小
        
        Args:
            account_value: 账户价值
            
        Returns:
            合约数量
        '''
        # [在这里实现计算仓位大小的逻辑]
        pass
        
    def run(self, data: pd.DataFrame, account_value: float = 100000) -> Dict:
        '''
        运行策略
        
        Args:
            data: 历史数据
            account_value: 账户价值
            
        Returns:
            策略执行结果
        '''
        # [在这里实现策略运行的主逻辑]
        pass
```

现在请为{symbol}创建一个完整、详细、可执行的{strategy_type}期权策略，填充所有必要的逻辑和功能。
"""
        
        return prompt
    
    def batch_generate_strategies(self, symbols: List[str], count_per_symbol: int = 3) -> Dict[str, List[str]]:
        """
        批量生成策略
        
        Args:
            symbols: 交易标的列表
            count_per_symbol: 每个标的生成的策略数量
            
        Returns:
            标的与生成的策略文件路径字典
        """
        results = {}
        
        for symbol in symbols:
            strategy_files = []
            
            for _ in range(count_per_symbol):
                # 随机选择策略类型
                strategy_type = random.choice(self.strategy_types)
                
                # 随机选择市场条件
                market_conditions = ["上涨", "下跌", "震荡", None]
                market_condition = random.choice(market_conditions)
                
                # 生成策略
                strategy_file = self.generate_strategy(symbol, strategy_type, market_condition)
                
                if strategy_file:
                    strategy_files.append(strategy_file)
                    # 短暂延迟，避免AI服务限流
                    time.sleep(2)
            
            results[symbol] = strategy_files
        
        return results

    def _generate_backup_strategy(self, symbol: str) -> str:
        """
        生成备用策略，用于AI生成失败时
        
        Args:
            symbol: 交易标的代码
            
        Returns:
            备用策略代码
        """
        return f"""#!/usr/bin/env python
'''
备用期权策略: 保护性看跌策略
为 {symbol} 标的自动生成的备用策略
'''

import datetime
import pandas as pd
import numpy as np

class ProtectivePutStrategy:
    '''
    保护性看跌策略
    在持有标的的同时购买看跌期权作为保险
    '''
    
    def __init__(self):
        self.symbol = "{symbol}"
        self.position = None
        self.put_position = None
        self.stop_loss_pct = 0.05  # 5%止损
        self.profit_target_pct = 0.15  # 15%止盈
        
    def get_option_expiration(self, current_date):
        '''获取合适的到期日期，约30-45天'''
        days_to_add = 45
        expiry = current_date + datetime.timedelta(days=days_to_add)
        return expiry.strftime('%Y-%m-%d')
    
    def get_strike_price(self, current_price):
        '''获取合适的行权价，略低于当前价格'''
        return round(current_price * 0.95)
    
    def should_enter(self, data):
        '''入场条件判断'''
        if self.position is not None:
            return False
            
        # 简单策略：20日均线上方入场
        if len(data) < 20:
            return False
            
        current_price = data['close'].iloc[-1]
        sma_20 = data['close'].rolling(20).mean().iloc[-1]
        
        return current_price > sma_20
    
    def should_exit(self, data):
        '''出场条件判断'''
        if self.position is None:
            return False
            
        current_price = data['close'].iloc[-1]
        entry_price = self.position['price']
        
        # 止损
        if current_price <= entry_price * (1 - self.stop_loss_pct):
            return True
            
        # 止盈
        if current_price >= entry_price * (1 + self.profit_target_pct):
            return True
            
        return False
    
    def enter_trade(self, data, account, broker):
        '''执行入场操作'''
        current_price = data['close'].iloc[-1]
        current_date = datetime.datetime.now().date()
        
        # 1. 买入标的
        self.position = {
            'price': current_price,
            'date': current_date,
            'quantity': 100  # 假设买入100股
        }
        
        # 2. 买入保护性看跌期权
        expiry = self.get_option_expiration(current_date)
        strike = self.get_strike_price(current_price)
        
        self.put_position = {
            'expiry': expiry,
            'strike': strike,
            'date': current_date,
            'quantity': 1  # 1张期权合约(对应100股)
        }
        
        return f"已入场 {self.symbol}：买入100股 + 1张行权价{strike}的看跌期权"
    
    def exit_trade(self, data, account, broker):
        '''执行出场操作'''
        if self.position is None:
            return "无持仓，不执行出场"
            
        current_price = data['close'].iloc[-1]
        entry_price = self.position['price']
        pnl_pct = (current_price - entry_price) / entry_price
        
        self.position = None
        self.put_position = None
        
        return f"已出场 {self.symbol}：平仓获利 {pnl_pct:.2%}"
    
    def on_data(self, data, account, broker):
        '''处理新数据'''
        if self.position is None and self.should_enter(data):
            return self.enter_trade(data, account, broker)
        elif self.position is not None and self.should_exit(data):
            return self.exit_trade(data, account, broker)
        
        return None  # 无操作

# 策略实例
strategy = ProtectivePutStrategy()

# 直接运行时的示例用法
if __name__ == "__main__":
    # 确保日志目录存在
    os.makedirs("logs", exist_ok=True)
    
    # 创建策略生成器
    engine = OptionStrategyPromptEngine()
    
    # 生成单个策略示例
    strategy_file = engine.generate_strategy("SPY", "call_selling", "震荡")
    
    if strategy_file:
        print(f"成功生成策略: {strategy_file}")
    else:
        print("策略生成失败")
    
    # 批量生成策略示例
    symbols = ["SPY", "QQQ", "TSLA", "ETH-USD"]
    results = engine.batch_generate_strategies(symbols, count_per_symbol=1)
    
    for symbol, files in results.items():
        print(f"{symbol} 策略文件:")
        for file in files:
            print(f"  - {file}") 