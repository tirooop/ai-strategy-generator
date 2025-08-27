# AI Strategy Generator

An advanced AI-powered trading strategy generator that uses Large Language Models (LLMs) to automatically create, test, and evolve trading strategies with a focus on options trading.

![AI Strategy Generator](https://via.placeholder.com/800x400.png?text=AI+Strategy+Generator)

## 🌟 Key Features

### AI-Powered Strategy Generation
- **LLM Integration**: Uses OpenAI, DeepSeek, and local LLMs for strategy generation
- **Natural Language Input**: Generate strategies using plain English descriptions
- **Context-Aware Generation**: Market-aware strategy creation based on current conditions
- **Multi-Strategy Support**: Generate strategies for stocks, options, and futures

### Automated Strategy Testing
- **Comprehensive Backtesting**: Full historical data backtesting with multiple metrics
- **Performance Evaluation**: Detailed performance analysis and risk assessment
- **Strategy Comparison**: Side-by-side comparison of multiple strategies
- **Optimization Suggestions**: AI-driven strategy improvement recommendations

### Options Trading Focus
- **Options-Specific Strategies**: Specialized strategies for options trading
- **Greeks Analysis**: Delta, Gamma, Theta, Vega risk management
- **Volatility Modeling**: Implied volatility surface analysis
- **Options Chain Analysis**: Comprehensive options data processing

### Strategy Evolution
- **Continuous Improvement**: Iterative strategy refinement
- **Market Adaptation**: Dynamic strategy adjustment to market conditions
- **Performance Tracking**: Long-term strategy performance monitoring
- **Evolution History**: Complete strategy evolution tracking

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API Key (or other LLM provider)
- Historical market data access
- Basic understanding of trading strategies

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/ai-strategy-generator.git
cd ai-strategy-generator
```

2. **Create virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Configure API keys**:
```bash
cp config.example.yaml config.yaml
# Edit config.yaml with your API keys
```

## 🧠 Usage Examples

### Generate a New Strategy

```python
from ai_strategy_generator import StrategyGenerator

# Initialize the generator
generator = StrategyGenerator(
    api_key="your-openai-api-key",
    model="gpt-4"
)

# Generate a strategy based on market conditions
strategy = generator.generate_strategy(
    description="Create a bullish options strategy for tech stocks in a volatile market",
    market_conditions="high volatility, tech sector rally",
    risk_tolerance="moderate",
    time_horizon="1 month"
)

print(strategy.code)
print(strategy.description)
```

### Backtest a Strategy

```python
from ai_strategy_generator import StrategyBacktester

# Initialize the backtester
backtester = StrategyBacktester()

# Backtest the generated strategy
results = backtester.backtest_strategy(
    strategy_code=strategy.code,
    symbols=["AAPL", "MSFT", "GOOGL"],
    start_date="2023-01-01",
    end_date="2023-12-31",
    initial_capital=100000
)

print(f"Total Return: {results.total_return:.2%}")
print(f"Sharpe Ratio: {results.sharpe_ratio:.2f}")
print(f"Max Drawdown: {results.max_drawdown:.2%}")
```

### Run Strategy Evolution

```python
from ai_strategy_generator import StrategyEvolution

# Initialize evolution engine
evolution = StrategyEvolution()

# Run evolution process
best_strategy = evolution.evolve_strategy(
    base_strategy=strategy,
    iterations=10,
    population_size=50,
    fitness_metric="sharpe_ratio"
)

print(f"Best Strategy Performance: {best_strategy.performance}")
```

## 📊 Strategy Types

### Options Strategies
- **Covered Call**: Generate covered call strategies with optimal strike selection
- **Iron Condor**: Create iron condor strategies for range-bound markets
- **Butterfly Spread**: Design butterfly spreads for specific price targets
- **Calendar Spread**: Generate calendar spreads for time decay strategies
- **Straddle/Strangle**: Create volatility strategies for earnings events

### Stock Strategies
- **Momentum Trading**: Generate momentum-based trading strategies
- **Mean Reversion**: Create mean reversion strategies for range-bound markets
- **Breakout Trading**: Design breakout strategies for trending markets
- **Arbitrage**: Generate arbitrage opportunities across markets

### Risk Management
- **Position Sizing**: Automatic position sizing based on risk tolerance
- **Stop Loss**: Dynamic stop loss calculation
- **Hedging**: Automatic hedging strategies
- **Portfolio Diversification**: Multi-asset portfolio strategies

## 🔧 Configuration

### API Configuration
```yaml
# config.yaml
api:
  openai:
    api_key: "your-openai-api-key"
    model: "gpt-4"
    max_tokens: 2000
  
  deepseek:
    api_key: "your-deepseek-api-key"
    model: "deepseek-chat"
  
  local:
    model_path: "path/to/local/model"
    device: "cuda"  # or "cpu"

backtesting:
  data_source: "yfinance"  # or "alpha_vantage", "ibkr"
  default_commission: 0.001
  slippage: 0.0001
  
evolution:
  population_size: 50
  generations: 100
  mutation_rate: 0.1
  crossover_rate: 0.8
```

### Strategy Templates
```python
# Custom strategy template
STRATEGY_TEMPLATE = """
def {strategy_name}(data, params):
    \"\"\"
    {strategy_description}
    
    Parameters:
    - data: Market data DataFrame
    - params: Strategy parameters
    
    Returns:
    - signals: Trading signals DataFrame
    \"\"\"
    
    # Strategy implementation
    {strategy_logic}
    
    return signals
"""
```

## 📈 Performance Metrics

### Backtesting Metrics
- **Total Return**: Overall strategy performance
- **Annualized Return**: Yearly return rate
- **Sharpe Ratio**: Risk-adjusted return measure
- **Sortino Ratio**: Downside risk-adjusted return
- **Maximum Drawdown**: Peak-to-trough decline
- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: Ratio of gross profit to gross loss
- **Calmar Ratio**: Annual return to maximum drawdown

### Risk Metrics
- **Value at Risk (VaR)**: Potential loss at confidence level
- **Expected Shortfall**: Average loss beyond VaR
- **Beta**: Market correlation measure
- **Alpha**: Excess return over market
- **Volatility**: Standard deviation of returns

## 🛠️ Advanced Features

### Custom Strategy Templates
```python
# Create custom strategy template
template = StrategyTemplate(
    name="Custom Options Strategy",
    description="A custom options strategy template",
    parameters={
        "delta_threshold": (0.1, 0.9),
        "gamma_limit": (0.01, 0.1),
        "theta_target": (-100, -10)
    }
)

# Generate strategy using template
strategy = generator.generate_from_template(template, market_conditions)
```

### Multi-Objective Optimization
```python
# Optimize for multiple objectives
optimizer = MultiObjectiveOptimizer()

results = optimizer.optimize(
    strategy=base_strategy,
    objectives=["maximize_return", "minimize_drawdown", "maximize_sharpe"],
    weights=[0.4, 0.3, 0.3]
)
```

### Strategy Validation
```python
# Validate strategy robustness
validator = StrategyValidator()

validation_results = validator.validate(
    strategy=strategy,
    validation_periods=["2022", "2023", "2024"],
    stress_tests=["market_crash", "high_volatility", "low_liquidity"]
)
```

## 📁 Project Structure

```
ai-strategy-generator/
├── core/
│   ├── generator.py          # Main strategy generator
│   ├── backtester.py          # Strategy backtesting engine
│   ├── evaluator.py           # Performance evaluation
│   └── evolution.py           # Strategy evolution engine
├── templates/
│   ├── options_strategies.py  # Options strategy templates
│   ├── stock_strategies.py     # Stock strategy templates
│   └── risk_management.py      # Risk management templates
├── data/
│   ├── market_data.py          # Market data handling
│   └── options_data.py         # Options data processing
├── utils/
│   ├── metrics.py              # Performance metrics
│   ├── validation.py           # Strategy validation
│   └── visualization.py        # Results visualization
├── examples/
│   ├── basic_usage.py           # Basic usage examples
│   ├── advanced_usage.py        # Advanced usage examples
│   └── custom_templates.py      # Custom template examples
├── tests/
│   ├── test_generator.py        # Generator tests
│   ├── test_backtester.py       # Backtester tests
│   └── test_evaluator.py        # Evaluator tests
├── config.yaml                  # Configuration file
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🎯 Use Cases

### Individual Traders
- Generate personalized trading strategies
- Test strategies before live trading
- Optimize existing strategies
- Learn from AI-generated examples

### Quantitative Researchers
- Research new trading strategies
- Validate trading hypotheses
- Compare strategy performance
- Develop strategy frameworks

### Financial Institutions
- Generate institutional-grade strategies
- Risk management strategy development
- Portfolio optimization strategies
- Market research and analysis

## 🤝 Contributing

1. Fork the project
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This software is for educational and research purposes only. Do not risk money you cannot afford to lose. USE THE SOFTWARE AT YOUR OWN RISK. THE AUTHORS AND ALL AFFILIATES ASSUME NO RESPONSIBILITY FOR YOUR TRADING RESULTS.

## 📞 Contact

- Email: your.email@example.com
- GitHub: @your_username
- LinkedIn: your_username

## 🙏 Acknowledgments

Thanks to all developers and researchers who contributed to this project.

---

**⭐ If this project helps you, please give us a star!** 