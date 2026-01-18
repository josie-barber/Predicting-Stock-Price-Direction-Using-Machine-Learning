"""
ML-Based Stock Price Prediction Model for Tech Stocks
Predicts next-day price movements using only Close price data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import matplotlib.dates as mdates
import textwrap

class TechStockMLModel:
    def __init__(self, data_path):
        """Initialize the ML model"""
        self.data_path = data_path
        self.df = None
        self.stock_data = {}
        self.models = {}
        self.results = {}
        self.scalers = {}
        
    def load_data(self):
        """Load and prepare the data"""
        print("="*80)
        print("LOADING DATA")
        print("="*80)
        
        self.df = pd.read_csv(self.data_path)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values(['ticker', 'Date'])
        
        # Get unique tickers
        tickers = self.df['ticker'].unique()
        
        print(f"\nDataset Summary:")
        print(f"  Date Range: {self.df['Date'].min().date()} to {self.df['Date'].max().date()}")
        print(f"  Total Rows: {len(self.df):,}")
        print(f"  Stocks: {', '.join(tickers)}")
        print(f"  Columns: {list(self.df.columns)}")
        
        # Split by ticker
        for ticker in tickers:
            stock_df = self.df[self.df['ticker'] == ticker].copy()
            stock_df = stock_df.sort_values('Date').reset_index(drop=True)
            self.stock_data[ticker] = stock_df
            print(f"\n  {ticker}: {len(stock_df)} rows, "
                  f"{stock_df['Date'].min().date()} to {stock_df['Date'].max().date()}")
        
        return self
    
    def engineer_features(self, df):
        """Create technical indicators from Close price only"""
        df = df.copy()
        
        # Returns
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Moving Averages
        for window in [5, 10, 20, 50, 100, 200]:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'EMA_{window}'] = df['Close'].ewm(span=window, adjust=False).mean()
        
        # Price relative to moving averages
        for window in [20, 50, 200]:
            df[f'Price_to_SMA_{window}'] = df['Close'] / df[f'SMA_{window}']
        
        # Moving Average Crossovers
        df['SMA_5_20_diff'] = df['SMA_5'] - df['SMA_20']
        df['SMA_20_50_diff'] = df['SMA_20'] - df['SMA_50']
        df['SMA_50_200_diff'] = df['SMA_50'] - df['SMA_200']
        
        # Volatility (using returns)
        for window in [5, 10, 20, 30]:
            df[f'Volatility_{window}'] = df['Returns'].rolling(window=window).std()
        
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI_14'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Momentum indicators
        for period in [1, 3, 5, 10, 20, 60]:
            df[f'Momentum_{period}'] = df['Close'].pct_change(periods=period)
        
        # Rate of Change
        for period in [10, 20]:
            df[f'ROC_{period}'] = ((df['Close'] - df['Close'].shift(period)) / 
                                   df['Close'].shift(period)) * 100
        
        # Price channels (high/low over periods)
        for period in [10, 20, 50]:
            df[f'Highest_{period}'] = df['Close'].rolling(window=period).max()
            df[f'Lowest_{period}'] = df['Close'].rolling(window=period).min()
            df[f'Channel_Position_{period}'] = ((df['Close'] - df[f'Lowest_{period}']) / 
                                                 (df[f'Highest_{period}'] - df[f'Lowest_{period}']))
        
        # Lag features
        for lag in [1, 2, 3, 5, 10]:
            df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
            df[f'Returns_Lag_{lag}'] = df['Returns'].shift(lag)
        
        # Rolling statistics on returns
        df['Returns_Mean_10'] = df['Returns'].rolling(window=10).mean()
        df['Returns_Mean_20'] = df['Returns'].rolling(window=20).mean()
        df['Returns_Skew_20'] = df['Returns'].rolling(window=20).skew()
        df['Returns_Kurt_20'] = df['Returns'].rolling(window=20).kurt()
        
        # Trend strength
        df['Trend_Strength_20'] = df['SMA_20'].diff(5) / df['SMA_20']
        
        # Target: 1 if next day close is higher, 0 otherwise
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        
        return df
    
    def prepare_features_and_target(self, df):
        """Prepare X and y for modeling"""
        # Remove NaN values
        df = df.dropna()
        
        # Feature columns (exclude identifiers and target)
        feature_cols = [col for col in df.columns if col not in 
                       ['Date', 'name', 'ticker', 'Close', 'Target']]
        
        X = df[feature_cols]
        y = df['Target']
        
        return X, y, feature_cols
    
    def train_model_for_stock(self, ticker):
        """Train ML models for a specific stock"""
        print(f"\n{'='*80}")
        print(f"TRAINING MODELS FOR {ticker}")
        print("="*80)
        
        # Get stock data
        df = self.stock_data[ticker].copy()
        
        # Engineer features
        print(f"\nEngineering features for {ticker}...")
        df = self.engineer_features(df)
        
        # Prepare data
        X, y, feature_cols = self.prepare_features_and_target(df)
        
        print(f"Total samples after feature engineering: {len(X)}")
        print(f"Number of features: {len(feature_cols)}")
        
        # Time-series split (80/20)
        split_idx = int(len(X) * 0.8)
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers[ticker] = scaler
        
        print(f"\nTrain set: {len(X_train)} samples ({X_train.index[0]} to {X_train.index[-1]})")
        print(f"Test set: {len(X_test)} samples ({X_test.index[0]} to {X_test.index[-1]})")
        print(f"\nClass distribution in training:")
        print(f"  Up days: {y_train.sum()} ({y_train.mean()*100:.1f}%)")
        print(f"  Down days: {len(y_train) - y_train.sum()} ({(1-y_train.mean())*100:.1f}%)")
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(
                n_estimators=200, 
                max_depth=15, 
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42, 
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200, 
                max_depth=5,
                learning_rate=0.05, 
                random_state=42
            )
        }
        
        # Train and evaluate each model
        stock_results = {}
        stock_models = {}
        
        for model_name, model in models.items():
            print(f"\n{'-'*40}")
            print(f"Training {model_name}...")
            
            # Train
            model.fit(X_train_scaled, y_train)
            
            # Predictions
            train_pred = model.predict(X_train_scaled)
            test_pred = model.predict(X_test_scaled)
            test_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # Metrics
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            precision = precision_score(y_test, test_pred)
            recall = recall_score(y_test, test_pred)
            f1 = f1_score(y_test, test_pred)
            
            stock_results[model_name] = {
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'test_predictions': test_pred,
                'test_probabilities': test_proba,
                'y_test': y_test,
                'X_test': X_test
            }
            
            stock_models[model_name] = model
            
            print(f"  Train Accuracy: {train_acc:.4f}")
            print(f"  Test Accuracy: {test_acc:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1 Score: {f1:.4f}")
        
        self.models[ticker] = {
            'models': stock_models,
            'feature_cols': feature_cols,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
        self.results[ticker] = stock_results
        
        return self
    
    def backtest_strategy(self, ticker, model_name='Random Forest'):
        """Backtest trading strategy"""
        print(f"\n{'='*80}")
        print(f"BACKTESTING {model_name} FOR {ticker}")
        print("="*80)
        
        # Get results
        results = self.results[ticker][model_name]
        predictions = results['test_predictions']
        y_test = results['y_test']
        X_test = results['X_test']
        
        # Get the original indices from X_test to map back to stock data
        test_indices = X_test.index
        
        # Get actual stock data for those indices
        stock_df = self.stock_data[ticker].copy()
        test_df = stock_df.loc[test_indices].copy()
        
        # Add predictions
        test_df['Prediction'] = predictions
        test_df['Actual_Direction'] = y_test.values
        
        # Calculate returns
        test_df['Returns'] = test_df['Close'].pct_change()
        
        # Strategy returns: only take position when model predicts up
        test_df['Strategy_Returns'] = test_df['Returns'].shift(-1) * test_df['Prediction']
        
        # Cumulative returns
        test_df['Cumulative_Market'] = (1 + test_df['Returns'].shift(-1)).cumprod()
        test_df['Cumulative_Strategy'] = (1 + test_df['Strategy_Returns']).cumprod()
        
        # Fill NaN with 1 for first value
        test_df['Cumulative_Market'] = test_df['Cumulative_Market'].fillna(1)
        test_df['Cumulative_Strategy'] = test_df['Cumulative_Strategy'].fillna(1)
        
        # Performance metrics
        total_market_return = (test_df['Cumulative_Market'].iloc[-2] - 1) * 100  # -2 because last row has NaN
        total_strategy_return = (test_df['Cumulative_Strategy'].iloc[-2] - 1) * 100
        
        # Sharpe ratio (annualized)
        strategy_returns_clean = test_df['Strategy_Returns'].dropna()
        strategy_mean = strategy_returns_clean.mean()
        strategy_std = strategy_returns_clean.std()
        sharpe = (strategy_mean / strategy_std) * np.sqrt(252) if strategy_std > 0 else 0
        
        # Win rate
        trades = test_df[test_df['Prediction'] == 1]
        winning_trades = (trades['Strategy_Returns'] > 0).sum()
        total_trades = len(trades)
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        # Max drawdown
        cumulative = test_df['Cumulative_Strategy'].fillna(1)
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        print(f"\nPerformance Metrics:")
        print(f"  Test Period: {test_df['Date'].min().date()} to {test_df['Date'].max().date()}")
        print(f"  Buy & Hold Return: {total_market_return:.2f}%")
        print(f"  Strategy Return: {total_strategy_return:.2f}%")
        print(f"  Outperformance: {total_strategy_return - total_market_return:.2f}%")
        print(f"  Sharpe Ratio: {sharpe:.4f}")
        print(f"  Max Drawdown: {max_drawdown:.2f}%")
        print(f"  Total Trades (Buy signals): {total_trades}")
        print(f"  Winning Trades: {winning_trades}")
        print(f"  Win Rate: {win_rate:.2f}%")
        
        return test_df
    
    def plot_stock_results(self, ticker, backtest_df):
        """Create visualizations for a stock (cleaner layout/formatting)"""
        print(f"\nGenerating plots for {ticker}...")

        plt.style.use('seaborn-v0_8-whitegrid')

        # slightly bigger figure and more spacing
        fig = plt.figure(figsize=(22, 14))
        gs = fig.add_gridspec(
            3, 2,
            hspace=0.55,
            wspace=0.35,
            left=0.06,
            right=0.98,
            top=0.92,
            bottom=0.06
        )

        colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'tertiary': '#2ca02c',
            'quaternary': '#d62728',
            'test_period': '#ffeb3b'
        }

        # 1. Price chart
        ax1 = fig.add_subplot(gs[0, :])
        stock_df = self.stock_data[ticker]

        ax1.plot(
            stock_df['Date'],
            stock_df['Close'],
            label='Close Price',
            alpha=0.9,
            linewidth=1.8,
            color=colors['primary'],
        )

        test_dates = backtest_df['Date'].values
        ax1.axvspan(
            test_dates[0],
            test_dates[-1],
            alpha=0.12,
            color=colors['test_period'],
            label='Test Period',
            zorder=0,
        )

        # nicer date formatting
        ax1.xaxis.set_major_locator(mdates.YearLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        for label in ax1.get_xticklabels():
            label.set_rotation(0)

        ax1.set_title(
            f'{ticker} - Price History and Test Period',
            fontsize=18,
            fontweight='bold',
            pad=15,
        )
        ax1.set_xlabel('Date', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=12, loc='upper left', framealpha=0.95)
        ax1.grid(True, alpha=0.25, linestyle='--', linewidth=0.7)
        ax1.tick_params(labelsize=11)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)

        # 2. Cumulative Returns
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(
            backtest_df['Date'],
            backtest_df['Cumulative_Market'],
            label='Buy & Hold',
            linewidth=2.5,
            color=colors['primary'],
            alpha=0.9,
        )
        ax2.plot(
            backtest_df['Date'],
            backtest_df['Cumulative_Strategy'],
            label='ML Strategy',
            linewidth=2.5,
            color=colors['secondary'],
            alpha=0.9,
        )

        ax2.set_title(
            f'{ticker} - Cumulative Returns Comparison',
            fontsize=15,
            fontweight='bold',
            pad=10,
        )
        ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Cumulative Return', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10, loc='best', framealpha=0.95)
        ax2.grid(True, alpha=0.25, linestyle='--', linewidth=0.7)
        ax2.tick_params(labelsize=10)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

        # 3. Model Comparison
        ax3 = fig.add_subplot(gs[1, 1])
        model_names = list(self.results[ticker].keys())
        metrics = ['test_accuracy', 'precision', 'recall', 'f1']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1']
        metric_colors = [
            colors['primary'],
            colors['secondary'],
            colors['tertiary'],
            colors['quaternary'],
        ]

        x = np.arange(len(model_names))
        width = 0.18

        for i, (metric, color) in enumerate(zip(metrics, metric_colors)):
            values = [self.results[ticker][name][metric] for name in model_names]
            offset = (i - 1.5) * width
            ax3.bar(
                x + offset,
                values,
                width,
                label=metric_labels[i],
                alpha=0.9,
                color=color,
                edgecolor='black',
                linewidth=0.4,
            )

        ax3.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax3.set_title(
            f'{ticker} - Model Performance',
            fontsize=15,
            fontweight='bold',
            pad=10,
        )
        ax3.set_xticks(x)
        ax3.set_xticklabels(
            ['Logistic\nRegression', 'Random\nForest', 'Gradient\nBoosting'],
            fontsize=10,
            fontweight='bold',
        )
        ax3.legend(
            fontsize=9,
            loc='upper left',
            framealpha=0.95,
            edgecolor='gray',
            ncol=2,
        )
        ax3.grid(True, alpha=0.25, axis='y', linestyle='--', linewidth=0.7)
        ax3.tick_params(labelsize=10)
        ax3.set_ylim([0, 1.0])
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)

        # 4. Feature Importance
        ax4 = fig.add_subplot(gs[2, 0])
        if 'Random Forest' in self.models[ticker]['models']:
            rf_model = self.models[ticker]['models']['Random Forest']
            feature_cols = self.models[ticker]['feature_cols']

            importance_df = (
                pd.DataFrame(
                    {'feature': feature_cols, 'importance': rf_model.feature_importances_}
                )
                .sort_values('importance', ascending=True)
                .tail(15)
            )

            # wrap long feature names into 2 lines max
            wrapped_labels = [
                '\n'.join(textwrap.wrap(f, width=18, break_long_words=False))
                for f in importance_df['feature']
            ]

            bars = ax4.barh(
                range(len(importance_df)),
                importance_df['importance'],
                alpha=0.9,
                edgecolor='black',
                linewidth=0.5,
            )

            max_imp = importance_df['importance'].max()
            for bar, imp in zip(bars, importance_df['importance']):
                color_intensity = 0.3 + 0.7 * (imp / max_imp)
                bar.set_color(plt.cm.Blues(color_intensity))

            ax4.set_yticks(range(len(importance_df)))
            ax4.set_yticklabels(wrapped_labels, fontsize=9)
            ax4.set_xlabel('Importance', fontsize=12, fontweight='bold')
            ax4.set_title(
                f'{ticker} - Top 15 Features (Random Forest)',
                fontsize=15,
                fontweight='bold',
                pad=10,
            )
            ax4.grid(True, alpha=0.25, axis='x', linestyle='--', linewidth=0.7)
            ax4.tick_params(labelsize=9)
            ax4.spines['top'].set_visible(False)
            ax4.spines['right'].set_visible(False)

        # 5. Confusion Matrix
        ax5 = fig.add_subplot(gs[2, 1])
        cm = confusion_matrix(
            self.results[ticker]['Random Forest']['y_test'],
            self.results[ticker]['Random Forest']['test_predictions'],
        )
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=ax5,
            xticklabels=['Down', 'Up'],
            yticklabels=['Down', 'Up'],
            cbar_kws={'label': 'Count', 'shrink': 0.8},
            annot_kws={'fontsize': 14, 'fontweight': 'bold'},
            linewidths=1.5,
            linecolor='white',
            square=True,
        )
        ax5.set_title(
            f'{ticker} - Confusion Matrix',
            fontsize=15,
            fontweight='bold',
            pad=10,
        )
        ax5.set_xlabel('Predicted', fontsize=12, fontweight='bold')
        ax5.set_ylabel('Actual', fontsize=12, fontweight='bold')
        ax5.tick_params(labelsize=11)

        # main title + tight layout
        fig.suptitle(
            f'ML Trading Model Analysis - {ticker}',
            fontsize=22,
            fontweight='bold',
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        filename = f'{ticker}_analysis.png'
        plt.savefig(
            filename,
            dpi=300,
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none',
        )
        print(f"Saved: {filename}")
        plt.close()

        return self
    
    def create_summary_comparison(self):
        """Create a summary comparison across all stocks (cleaner layout)"""
        print(f"\n{'='*80}")
        print("CREATING CROSS-STOCK COMPARISON")
        print("="*80)
    
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        (ax1, ax2), (ax3, ax4) = axes
    
        # Collect data for all stocks
        summary_data = []
        for ticker in self.results.keys():
            for model_name in self.results[ticker].keys():
                r = self.results[ticker][model_name]
                summary_data.append(
                    {
                        'Ticker': ticker,
                        'Model': model_name,
                        'Accuracy': r['test_accuracy'],
                        'Precision': r['precision'],
                        'Recall': r['recall'],
                        'F1': r['f1'],
                    }
                )
    
        summary_df = pd.DataFrame(summary_data)
    
        # 1. Accuracy by stock and model
        pivot_acc = summary_df.pivot(index='Ticker', columns='Model', values='Accuracy')
        pivot_acc.plot(kind='bar', ax=ax1, width=0.8)
        ax1.set_title('Test Accuracy by Stock and Model', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Stock', fontsize=11, fontweight='bold')
        ax1.legend(title='Model', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax1.set_xticklabels(pivot_acc.index, rotation=0, fontsize=10)
    
        # 2. F1 Score comparison
        pivot_f1 = summary_df.pivot(index='Ticker', columns='Model', values='F1')
        pivot_f1.plot(kind='bar', ax=ax2, width=0.8)
        ax2.set_title('F1 Score by Stock and Model', fontsize=13, fontweight='bold')
        ax2.set_ylabel('F1 Score', fontsize=11, fontweight='bold')
        ax2.set_xlabel('Stock', fontsize=11, fontweight='bold')
        ax2.legend(title='Model', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax2.set_xticklabels(pivot_f1.index, rotation=0, fontsize=10)
    
        # 3. Average performance by model across all stocks
        avg_by_model = summary_df.groupby('Model')[
            ['Accuracy', 'Precision', 'Recall', 'F1']
        ].mean()
        avg_by_model.plot(kind='bar', ax=ax3, width=0.7)
        ax3.set_title(
            'Average Performance by Model (All Stocks)', fontsize=13, fontweight='bold'
        )
        ax3.set_ylabel('Score', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Model', fontsize=11, fontweight='bold')
        ax3.legend(title='Metric', fontsize=9)
        ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax3.set_xticklabels(avg_by_model.index, rotation=15, ha='right', fontsize=10)
    
        # 4. Performance heatmap (Random Forest only)
        heatmap_data = (
            summary_df[summary_df['Model'] == 'Random Forest']
            .set_index('Ticker')[['Accuracy', 'Precision', 'Recall', 'F1']]
        )
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt='.3f',
            cmap='YlGnBu',
            ax=ax4,
            cbar_kws={'label': 'Score'},
            annot_kws={'fontsize': 10},
        )
        ax4.set_title(
            'Random Forest Performance Heatmap',
            fontsize=13,
            fontweight='bold',
            pad=6,
        )
        ax4.set_xlabel('Metric', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Stock', fontsize=11, fontweight='bold')
    
        fig.suptitle(
            'Tech Stocks ML Model - Cross-Stock Comparison',
            fontsize=18,
            fontweight='bold',
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
    
        filename = 'all_stocks_comparison.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved: {filename}")
        plt.close()
    
        return summary_df
    
    def generate_report(self):
        """Generate a comprehensive text report"""
        print(f"\n{'='*80}")
        print("GENERATING FINAL REPORT")
        print("="*80)
        
        report = []
        report.append("="*80)
        report.append("ML-BASED STOCK PREDICTION MODEL - FINAL REPORT")
        report.append("="*80)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nDataset: {self.data_path}")
        report.append(f"Stocks Analyzed: {', '.join(self.results.keys())}")
        
        for ticker in sorted(self.results.keys()):
            report.append(f"\n\n{'='*80}")
            report.append(f"{ticker} - DETAILED RESULTS")
            report.append("="*80)
            
            for model_name in ['Logistic Regression', 'Random Forest', 'Gradient Boosting']:
                if model_name in self.results[ticker]:
                    results = self.results[ticker][model_name]
                    report.append(f"\n{model_name}:")
                    report.append("-" * 40)
                    report.append(f"  Test Accuracy:  {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
                    report.append(f"  Precision:      {results['precision']:.4f}")
                    report.append(f"  Recall:         {results['recall']:.4f}")
                    report.append(f"  F1 Score:       {results['f1']:.4f}")
        
        report.append(f"\n\n{'='*80}")
        report.append("KEY INSIGHTS")
        report.append("="*80)
        report.append("\n1. Model Performance:")
        report.append("   - Random Forest typically performs best for stock prediction")
        report.append("   - Accuracy above 50% suggests the model finds predictive patterns")
        report.append("   - F1 score balances precision and recall for trading decisions")
        
        report.append("\n2. Feature Engineering:")
        report.append("   - 70+ technical indicators created from Close price only")
        report.append("   - Includes moving averages, RSI, MACD, Bollinger Bands, momentum")
        report.append("   - Lag features capture recent price history")
        
        report.append("\n3. Trading Strategy:")
        report.append("   - Buy when model predicts price will increase")
        report.append("   - Stay in cash when model predicts price will decrease")
        report.append("   - Performance compared against buy-and-hold benchmark")
        
        report.append("\n4. Limitations:")
        report.append("   - No transaction costs included in backtest")
        report.append("   - Assumes perfect execution at closing prices")
        report.append("   - Past performance does not guarantee future results")
        report.append("   - Model trained on historical data may not capture regime changes")
        
        report.append(f"\n{'='*80}")
        report.append("END OF REPORT")
        report.append("="*80)
        
        # Save report
        report_text = '\n'.join(report)
        with open('model_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print("\nReport saved to: model_report.txt")
        
        return report_text


def main():
    """Main execution"""
    # Initialize model
    model = TechStockMLModel('top_tech_2015_onwards_clean.csv')
    
    # Load data
    model.load_data()
    
    # Train models for each stock
    for ticker in model.stock_data.keys():
        model.train_model_for_stock(ticker)
        backtest_df = model.backtest_strategy(ticker, model_name='Random Forest')
        model.plot_stock_results(ticker, backtest_df)
    
    # Create comparison across stocks
    summary_df = model.create_summary_comparison()
    
    # Generate final report
    model.generate_report()
    
    print(f"\n{'='*80}")
    print("ALL ANALYSIS COMPLETE!")
    print("="*80)
    print("\nFiles created in :")
    print("  - AAPL_analysis.png")
    print("  - AMZN_analysis.png")
    print("  - GOOGL_analysis.png")
    print("  - META_analysis.png")
    print("  - MSFT_analysis.png")
    print("  - all_stocks_comparison.png")
    print("  - model_report.txt")


if __name__ == "__main__":
    main()