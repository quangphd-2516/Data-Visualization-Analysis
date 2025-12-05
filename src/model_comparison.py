"""
Module so sánh hiệu suất Random Forest Regression
giữa dữ liệu gốc và dữ liệu đã xử lý
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')


class ModelComparator:
    """Class so sánh hiệu suất model trên 2 dataset"""
    
    def __init__(self, df_raw, df_cleaned):
        """
        Khởi tạo ModelComparator
        
        Args:
            df_raw: DataFrame gốc (chưa xử lý)
            df_cleaned: DataFrame đã xử lý
        """
        self.df_raw = df_raw.copy()
        self.df_cleaned = df_cleaned.copy()
        
        self.model_raw = None
        self.model_cleaned = None
        
        self.X_train_raw = None
        self.X_test_raw = None
        self.y_train_raw = None
        self.y_test_raw = None
        
        self.X_train_cleaned = None
        self.X_test_cleaned = None
        self.y_train_cleaned = None
        self.y_test_cleaned = None
        
        self.metrics_raw = {}
        self.metrics_cleaned = {}
        
        self.label_encoders_raw = {}
        self.label_encoders_cleaned = {}
    
    def prepare_data_raw(self):
        """Chuẩn bị dữ liệu GỐC (xử lý tối thiểu)"""
        print("🔧 Chuẩn bị dữ liệu GỐC...")
        
        df = self.df_raw.copy()
        
        # Đổi tên cột cho khớp
        if 'adjusted_price_billion' in df.columns:
            df = df.rename(columns={'adjusted_price_billion': 'price_billion'})
        
        # Xử lý missing values đơn giản (fillna)
        # Numeric: điền median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        # Categorical: điền mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
        
        # Chọn features
        feature_cols = ['area', 'bedrooms', 'location', 'property_type', 
                       'legal_status', 'furniture', 'front_width']
        
        # Loại bỏ features không có trong data
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[feature_cols].copy()
        y = df['price_billion'].copy()
        
        # Encode categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders_raw[col] = le
        
        # Split train/test
        self.X_train_raw, self.X_test_raw, self.y_train_raw, self.y_test_raw = \
            train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"✓ Dữ liệu GỐC: {len(self.X_train_raw)} train, {len(self.X_test_raw)} test")
        print(f"✓ Features: {list(X.columns)}")
        
        return X, y
    
    def prepare_data_cleaned(self):
        """Chuẩn bị dữ liệu ĐÃ XỬ LÝ"""
        print("\n🔧 Chuẩn bị dữ liệu ĐÃ XỬ LÝ...")
        
        df = self.df_cleaned.copy()
        
        # Chọn features (bao gồm city, district từ feature engineering)
        feature_cols = ['area', 'bedrooms', 'front_width', 'property_type', 
                       'legal_status', 'furniture', 'city', 'district']
        
        # Loại bỏ features không có trong data
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[feature_cols].copy()
        y = df['price_billion'].copy()
        
        # Encode categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders_cleaned[col] = le
        
        # Split train/test (cùng random_state để công bằng)
        self.X_train_cleaned, self.X_test_cleaned, self.y_train_cleaned, self.y_test_cleaned = \
            train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"✓ Dữ liệu CLEANED: {len(self.X_train_cleaned)} train, {len(self.X_test_cleaned)} test")
        print(f"✓ Features: {list(X.columns)}")
        
        return X, y
    
    def train_model_raw(self, n_estimators=100, random_state=42):
        """Train Random Forest trên dữ liệu GỐC"""
        print("\n🌲 Training Random Forest trên dữ liệu GỐC...")
        
        self.model_raw = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.model_raw.fit(self.X_train_raw, self.y_train_raw)
        
        print("✓ Đã train xong model trên dữ liệu GỐC")
    
    def train_model_cleaned(self, n_estimators=100, random_state=42):
        """Train Random Forest trên dữ liệu ĐÃ XỬ LÝ"""
        print("\n🌲 Training Random Forest trên dữ liệu CLEANED...")
        
        self.model_cleaned = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.model_cleaned.fit(self.X_train_cleaned, self.y_train_cleaned)
        
        print("✓ Đã train xong model trên dữ liệu CLEANED")
    
    def evaluate_model(self, model, X_train, X_test, y_train, y_test, model_name):
        """Đánh giá hiệu suất model"""
        print(f"\n📊 Đánh giá model: {model_name}")
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Metrics
        metrics = {
            # Train metrics
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'train_r2': r2_score(y_train, y_train_pred),
            'train_mape': np.mean(np.abs((y_train - y_train_pred) / y_train)) * 100,
            
            # Test metrics
            'test_mae': mean_absolute_error(y_test, y_test_pred),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'test_r2': r2_score(y_test, y_test_pred),
            'test_mape': np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100,
            
            # Predictions
            'y_train': y_train,
            'y_train_pred': y_train_pred,
            'y_test': y_test,
            'y_test_pred': y_test_pred
        }
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                    scoring='neg_mean_absolute_error', n_jobs=-1)
        metrics['cv_mae'] = -cv_scores.mean()
        metrics['cv_mae_std'] = cv_scores.std()
        
        # Print metrics
        print(f"\n{'='*60}")
        print(f"KẾT QUẢ - {model_name}")
        print(f"{'='*60}")
        print(f"\n📈 TRAIN SET:")
        print(f"  - MAE:  {metrics['train_mae']:.4f} tỷ")
        print(f"  - RMSE: {metrics['train_rmse']:.4f} tỷ")
        print(f"  - R²:   {metrics['train_r2']:.4f}")
        print(f"  - MAPE: {metrics['train_mape']:.2f}%")
        
        print(f"\n📉 TEST SET:")
        print(f"  - MAE:  {metrics['test_mae']:.4f} tỷ")
        print(f"  - RMSE: {metrics['test_rmse']:.4f} tỷ")
        print(f"  - R²:   {metrics['test_r2']:.4f}")
        print(f"  - MAPE: {metrics['test_mape']:.2f}%")
        
        print(f"\n🔄 CROSS-VALIDATION (5-fold):")
        print(f"  - CV MAE: {metrics['cv_mae']:.4f} ± {metrics['cv_mae_std']:.4f} tỷ")
        
        print(f"{'='*60}\n")
        
        return metrics
    
    def compare_models(self):
        """So sánh 2 models"""
        print("\n" + "="*80)
        print("🔍 SO SÁNH HIỆU SUẤT 2 MODELS")
        print("="*80)
        
        # Evaluate raw model
        self.metrics_raw = self.evaluate_model(
            self.model_raw, 
            self.X_train_raw, self.X_test_raw,
            self.y_train_raw, self.y_test_raw,
            "DỮ LIỆU GỐC (Raw Data)"
        )
        
        # Evaluate cleaned model
        self.metrics_cleaned = self.evaluate_model(
            self.model_cleaned,
            self.X_train_cleaned, self.X_test_cleaned,
            self.y_train_cleaned, self.y_test_cleaned,
            "DỮ LIỆU ĐÃ XỬ LÝ (Cleaned Data)"
        )
        
        # So sánh
        print("\n" + "="*80)
        print("📊 BẢNG SO SÁNH")
        print("="*80)
        
        comparison_df = pd.DataFrame({
            'Chỉ số': ['Test MAE', 'Test RMSE', 'Test R²', 'Test MAPE', 'CV MAE'],
            'Raw Data': [
                f"{self.metrics_raw['test_mae']:.4f}",
                f"{self.metrics_raw['test_rmse']:.4f}",
                f"{self.metrics_raw['test_r2']:.4f}",
                f"{self.metrics_raw['test_mape']:.2f}%",
                f"{self.metrics_raw['cv_mae']:.4f}"
            ],
            'Cleaned Data': [
                f"{self.metrics_cleaned['test_mae']:.4f}",
                f"{self.metrics_cleaned['test_rmse']:.4f}",
                f"{self.metrics_cleaned['test_r2']:.4f}",
                f"{self.metrics_cleaned['test_mape']:.2f}%",
                f"{self.metrics_cleaned['cv_mae']:.4f}"
            ],
            'Cải thiện': [
                f"{((self.metrics_raw['test_mae'] - self.metrics_cleaned['test_mae']) / self.metrics_raw['test_mae'] * 100):.2f}%",
                f"{((self.metrics_raw['test_rmse'] - self.metrics_cleaned['test_rmse']) / self.metrics_raw['test_rmse'] * 100):.2f}%",
                f"{((self.metrics_cleaned['test_r2'] - self.metrics_raw['test_r2']) / self.metrics_raw['test_r2'] * 100):.2f}%",
                f"{((self.metrics_raw['test_mape'] - self.metrics_cleaned['test_mape']) / self.metrics_raw['test_mape'] * 100):.2f}%",
                f"{((self.metrics_raw['cv_mae'] - self.metrics_cleaned['cv_mae']) / self.metrics_raw['cv_mae'] * 100):.2f}%"
            ]
        })
        
        print(comparison_df.to_string(index=False))
        print("="*80)
        
        return comparison_df
    
    def plot_comparison(self, save_path='../outputs/figures/'):
        """Vẽ biểu đồ so sánh"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. So sánh metrics
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        metrics_names = ['MAE', 'RMSE', 'R²', 'MAPE']
        raw_values = [
            self.metrics_raw['test_mae'],
            self.metrics_raw['test_rmse'],
            self.metrics_raw['test_r2'],
            self.metrics_raw['test_mape']
        ]
        cleaned_values = [
            self.metrics_cleaned['test_mae'],
            self.metrics_cleaned['test_rmse'],
            self.metrics_cleaned['test_r2'],
            self.metrics_cleaned['test_mape']
        ]
        
        for idx, (ax, metric, raw_val, clean_val) in enumerate(zip(axes.flat, metrics_names, raw_values, cleaned_values)):
            x = ['Raw Data', 'Cleaned Data']
            y = [raw_val, clean_val]
            
            colors = ['salmon' if raw_val > clean_val else 'lightgreen',
                     'lightgreen' if raw_val > clean_val else 'salmon']
            if metric == 'R²':  # R² thì cao hơn là tốt
                colors = ['salmon', 'lightgreen']
            
            bars = ax.bar(x, y, color=colors, edgecolor='black', alpha=0.7)
            
            # Thêm giá trị
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}' if metric != 'MAPE' else f'{height:.2f}%',
                       ha='center', va='bottom', fontweight='bold')
            
            ax.set_title(f'{metric} Comparison', fontweight='bold', fontsize=12)
            ax.set_ylabel(metric)
            ax.grid(axis='y', alpha=0.3)
        
        plt.suptitle('SO SÁNH HIỆU SUẤT - RAW DATA vs CLEANED DATA', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path + 'model_comparison_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Đã lưu: {save_path}model_comparison_metrics.png")
        
        # 2. Actual vs Predicted
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Raw data
        axes[0].scatter(self.metrics_raw['y_test'], self.metrics_raw['y_test_pred'], 
                       alpha=0.6, s=100, edgecolors='black')
        axes[0].plot([self.metrics_raw['y_test'].min(), self.metrics_raw['y_test'].max()],
                    [self.metrics_raw['y_test'].min(), self.metrics_raw['y_test'].max()],
                    'r--', lw=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Price (tỷ VNĐ)', fontweight='bold')
        axes[0].set_ylabel('Predicted Price (tỷ VNĐ)', fontweight='bold')
        axes[0].set_title(f'RAW DATA\nR² = {self.metrics_raw["test_r2"]:.4f}', fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Cleaned data
        axes[1].scatter(self.metrics_cleaned['y_test'], self.metrics_cleaned['y_test_pred'],
                       alpha=0.6, s=100, edgecolors='black', color='lightgreen')
        axes[1].plot([self.metrics_cleaned['y_test'].min(), self.metrics_cleaned['y_test'].max()],
                    [self.metrics_cleaned['y_test'].min(), self.metrics_cleaned['y_test'].max()],
                    'r--', lw=2, label='Perfect Prediction')
        axes[1].set_xlabel('Actual Price (tỷ VNĐ)', fontweight='bold')
        axes[1].set_ylabel('Predicted Price (tỷ VNĐ)', fontweight='bold')
        axes[1].set_title(f'CLEANED DATA\nR² = {self.metrics_cleaned["test_r2"]:.4f}', fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.suptitle('ACTUAL vs PREDICTED PRICE', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path + 'model_comparison_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Đã lưu: {save_path}model_comparison_predictions.png")
        
        # 3. Feature importance comparison
        self.plot_feature_importance(save_path)
    
    def plot_feature_importance(self, save_path):
        """Vẽ biểu đồ tầm quan trọng features"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Raw data
        importance_raw = pd.DataFrame({
            'Feature': self.X_train_raw.columns,
            'Importance': self.model_raw.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        axes[0].barh(range(len(importance_raw)), importance_raw['Importance'], color='salmon', edgecolor='black')
        axes[0].set_yticks(range(len(importance_raw)))
        axes[0].set_yticklabels(importance_raw['Feature'])
        axes[0].set_xlabel('Importance')
        axes[0].set_title('FEATURE IMPORTANCE - RAW DATA', fontweight='bold')
        axes[0].grid(axis='x', alpha=0.3)
        
        # Cleaned data
        importance_cleaned = pd.DataFrame({
            'Feature': self.X_train_cleaned.columns,
            'Importance': self.model_cleaned.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        axes[1].barh(range(len(importance_cleaned)), importance_cleaned['Importance'], 
                    color='lightgreen', edgecolor='black')
        axes[1].set_yticks(range(len(importance_cleaned)))
        axes[1].set_yticklabels(importance_cleaned['Feature'])
        axes[1].set_xlabel('Importance')
        axes[1].set_title('FEATURE IMPORTANCE - CLEANED DATA', fontweight='bold')
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path + 'model_comparison_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✓ Đã lưu: {save_path}model_comparison_feature_importance.png")
    
    def generate_insights(self):
        """Tự động rút ra insights"""
        print("\n" + "="*80)
        print("💡 INSIGHTS VÀ KẾT LUẬN")
        print("="*80)
        
        # So sánh MAE
        mae_improve = ((self.metrics_raw['test_mae'] - self.metrics_cleaned['test_mae']) 
                      / self.metrics_raw['test_mae'] * 100)
        
        print(f"\n1️⃣ HIỆU QUẢ XỬ LÝ DỮ LIỆU:")
        if mae_improve > 0:
            print(f"   ✅ Xử lý dữ liệu CẢI THIỆN độ chính xác {mae_improve:.2f}%")
            print(f"   ✅ Sai số giảm từ {self.metrics_raw['test_mae']:.4f} → {self.metrics_cleaned['test_mae']:.4f} tỷ")
        else:
            print(f"   ⚠️ Xử lý dữ liệu CHƯA cải thiện rõ rệt ({mae_improve:.2f}%)")
        
        # So sánh R²
        r2_improve = ((self.metrics_cleaned['test_r2'] - self.metrics_raw['test_r2']) 
                     / self.metrics_raw['test_r2'] * 100)
        
        print(f"\n2️⃣ KHẢ NĂNG GIẢI THÍCH:")
        print(f"   - Raw Data: Model giải thích được {self.metrics_raw['test_r2']*100:.2f}% phương sai")
        print(f"   - Cleaned Data: Model giải thích được {self.metrics_cleaned['test_r2']*100:.2f}% phương sai")
        print(f"   - Cải thiện: {r2_improve:.2f}%")
        
        print(f"\n3️⃣ LỢI ÍCH CỦA DATA CLEANING:")
        print(f"   ✅ Xử lý missing values → Tránh mất thông tin")
        print(f"   ✅ Xử lý outliers → Model ổn định hơn")
        print(f"   ✅ Feature engineering (city, district) → Thêm thông tin hữu ích")
        print(f"   ✅ Chuẩn hóa dữ liệu → Dễ train model")
        
        print("\n" + "="*80)