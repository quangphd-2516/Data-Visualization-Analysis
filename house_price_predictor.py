"""
HỆ THỐNG DỰ ĐOÁN GIÁ NHÀ - RANDOM FOREST REGRESSION
Đồ án kết môn: Phân tích & Trực quan hóa dữ liệu + Học máy nâng cao

Author: [Tên của bạn]
Date: 2024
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
import os
import sys

warnings.filterwarnings('ignore')

# ============================================================================
# PHẦN 1: CẤU HÌNH
# ============================================================================

class Config:
    """Cấu hình đường dẫn và tham số"""
    DATA_PATH = "C:/vietnam-housing-analysis/data/processed/housing_data_cleaned.csv"  # Đường dẫn file dữ liệu
    OUTPUT_DIR = 'outputs/predictions/'  # Thư mục lưu kết quả
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    N_ESTIMATORS = 100


# ============================================================================
# PHẦN 2: XỬ LÝ DỮ LIỆU
# ============================================================================

class DataProcessor:
    """Class xử lý dữ liệu"""
    
    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.label_encoders = {}
        
    def load_data(self):
        """Load dữ liệu từ file CSV"""
        print("\n" + "="*80)
        print("📂 BƯỚC 1: LOAD DỮ LIỆU")
        print("="*80)
        
        try:
            self.df = pd.read_csv(self.filepath)
            print(f"✓ Đã load {len(self.df)} dòng dữ liệu")
            print(f"✓ Số cột: {len(self.df.columns)}")
            print(f"\n📋 Các cột: {list(self.df.columns)}")
            return True
        except FileNotFoundError:
            print(f"❌ Không tìm thấy file: {self.filepath}")
            print("💡 Hãy chạy notebook 01_data_cleaning.ipynb trước!")
            return False
        except Exception as e:
            print(f"❌ Lỗi khi load dữ liệu: {e}")
            return False
    
    def check_data_quality(self):
        """Kiểm tra chất lượng dữ liệu"""
        print("\n" + "="*80)
        print("🔍 BƯỚC 2: KIỂM TRA CHẤT LƯỢNG DỮ LIỆU")
        print("="*80)
        
        # Missing values
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print("\n⚠️ CÓ MISSING VALUES:")
            print(missing[missing > 0])
        else:
            print("\n✓ Không có missing values")
        
        # Kiểu dữ liệu
        print("\n📊 Kiểu dữ liệu:")
        print(self.df.dtypes)
        
        # Thống kê cơ bản
        print("\n📈 Thống kê cơ bản:")
        print(self.df.describe())
    
    def prepare_features(self):
        """Chuẩn bị features cho model"""
        print("\n" + "="*80)
        print("🔧 BƯỚC 3: CHUẨN BỊ FEATURES")
        print("="*80)
        
        # Chọn features
        feature_cols = ['area', 'bedrooms', 'front_width', 'property_type', 
                       'legal_status', 'furniture', 'city', 'district']
        
        # Loại bỏ features không có
        feature_cols = [col for col in feature_cols if col in self.df.columns]
        
        print(f"\n📋 Features được chọn: {feature_cols}")
        
        X = self.df[feature_cols].copy()
        y = self.df['price_billion'].copy()
        
        # Encode categorical variables
        print("\n🔤 Encoding categorical variables...")
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
            print(f"  ✓ Encoded '{col}': {len(le.classes_)} unique values")
        
        print(f"\n✓ Kích thước X: {X.shape}")
        print(f"✓ Kích thước y: {y.shape}")
        
        return X, y
    
    def get_feature_info(self):
        """Lấy thông tin về các features"""
        info = {}
        
        for col in self.df.columns:
            if col == 'price_billion':
                continue
                
            if self.df[col].dtype in ['int64', 'float64']:
                info[col] = {
                    'type': 'numeric',
                    'min': self.df[col].min(),
                    'max': self.df[col].max(),
                    'mean': self.df[col].mean()
                }
            else:
                info[col] = {
                    'type': 'categorical',
                    'unique': sorted(self.df[col].unique())
                }
        
        return info


# ============================================================================
# PHẦN 3: TRAINING MODEL
# ============================================================================

class HousePriceModel:
    """Class train và đánh giá Random Forest model"""
    
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.metrics = {}
        
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Chia train/test set"""
        print("\n" + "="*80)
        print("✂️ BƯỚC 4: CHIA TRAIN/TEST SET")
        print("="*80)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        self.feature_names = X.columns.tolist()
        
        print(f"\n✓ Training set: {len(self.X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"✓ Test set: {len(self.X_test)} samples ({test_size*100:.0f}%)")
        
    def train(self):
        """Train model"""
        print("\n" + "="*80)
        print("🌲 BƯỚC 5: TRAINING RANDOM FOREST MODEL")
        print("="*80)
        
        print(f"\n⏳ Đang train model với {self.model.n_estimators} trees...")
        self.model.fit(self.X_train, self.y_train)
        print("✓ Training hoàn tất!")
        
    def evaluate(self):
        """Đánh giá model"""
        print("\n" + "="*80)
        print("📊 BƯỚC 6: ĐÁNH GIÁ MODEL")
        print("="*80)
        
        # Predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Calculate metrics
        self.metrics = {
            'train_mae': mean_absolute_error(self.y_train, y_train_pred),
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, y_train_pred)),
            'train_r2': r2_score(self.y_train, y_train_pred),
            'train_mape': np.mean(np.abs((self.y_train - y_train_pred) / self.y_train)) * 100,
            
            'test_mae': mean_absolute_error(self.y_test, y_test_pred),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, y_test_pred)),
            'test_r2': r2_score(self.y_test, y_test_pred),
            'test_mape': np.mean(np.abs((self.y_test - y_test_pred) / self.y_test)) * 100,
            
            'y_test': self.y_test,
            'y_test_pred': y_test_pred
        }
        
        # Cross-validation
        print("\n⏳ Đang thực hiện Cross-Validation (5-fold)...")
        cv_scores = cross_val_score(
            self.model, self.X_train, self.y_train, 
            cv=5, scoring='neg_mean_absolute_error', n_jobs=-1
        )
        self.metrics['cv_mae'] = -cv_scores.mean()
        self.metrics['cv_mae_std'] = cv_scores.std()
        
        # Print results
        self._print_metrics()
        
    def _print_metrics(self):
        """In ra các chỉ số đánh giá"""
        print("\n" + "="*80)
        print("📈 KẾT QUẢ ĐÁNH GIÁ MODEL")
        print("="*80)
        
        print("\n🔹 TRAINING SET:")
        print(f"  • MAE:  {self.metrics['train_mae']:.4f} tỷ VNĐ")
        print(f"  • RMSE: {self.metrics['train_rmse']:.4f} tỷ VNĐ")
        print(f"  • R²:   {self.metrics['train_r2']:.4f}")
        print(f"  • MAPE: {self.metrics['train_mape']:.2f}%")
        
        print("\n🔹 TEST SET:")
        print(f"  • MAE:  {self.metrics['test_mae']:.4f} tỷ VNĐ")
        print(f"  • RMSE: {self.metrics['test_rmse']:.4f} tỷ VNĐ")
        print(f"  • R²:   {self.metrics['test_r2']:.4f}")
        print(f"  • MAPE: {self.metrics['test_mape']:.2f}%")
        
        print("\n🔹 CROSS-VALIDATION (5-fold):")
        print(f"  • CV MAE: {self.metrics['cv_mae']:.4f} ± {self.metrics['cv_mae_std']:.4f} tỷ VNĐ")
        
        print("\n" + "="*80)
        
        # Đánh giá
        print("\n💡 ĐÁNH GIÁ:")
        if self.metrics['test_r2'] > 0.8:
            print("  ✅ Model RẤT TỐT (R² > 0.8)")
        elif self.metrics['test_r2'] > 0.7:
            print("  ✅ Model TỐT (R² > 0.7)")
        elif self.metrics['test_r2'] > 0.5:
            print("  ⚠️ Model KHẤP KHỞI (R² > 0.5)")
        else:
            print("  ❌ Model CẦN CẢI THIỆN (R² < 0.5)")
        
        if self.metrics['test_mape'] < 15:
            print(f"  ✅ Sai số % rất thấp (MAPE = {self.metrics['test_mape']:.2f}%)")
        elif self.metrics['test_mape'] < 25:
            print(f"  ⚠️ Sai số % chấp nhận được (MAPE = {self.metrics['test_mape']:.2f}%)")
        else:
            print(f"  ❌ Sai số % cao (MAPE = {self.metrics['test_mape']:.2f}%)")
        
        print("="*80)
    
    def plot_results(self, output_dir='outputs/predictions/'):
        """Vẽ biểu đồ kết quả"""
        print("\n📊 Đang tạo biểu đồ...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Tăng kích thước figure và dpi
        fig, axes = plt.subplots(2, 2, figsize=(20, 14))
        
        # 1. Actual vs Predicted
        axes[0, 0].scatter(self.metrics['y_test'], self.metrics['y_test_pred'], 
                          alpha=0.6, s=80, edgecolors='black')
        axes[0, 0].plot([self.metrics['y_test'].min(), self.metrics['y_test'].max()],
                       [self.metrics['y_test'].min(), self.metrics['y_test'].max()],
                       'r--', lw=2, label='Perfect Prediction')
        axes[0, 0].set_xlabel('Actual Price (tỷ VNĐ)', fontweight='bold', fontsize=11)
        axes[0, 0].set_ylabel('Predicted Price (tỷ VNĐ)', fontweight='bold', fontsize=11)
        axes[0, 0].set_title(f'Actual vs Predicted\nR² = {self.metrics["test_r2"]:.4f}', 
                            fontweight='bold', fontsize=12)
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].tick_params(labelsize=9)
        
        # 2. Residual plot
        residuals = self.metrics['y_test'] - self.metrics['y_test_pred']
        axes[0, 1].scatter(self.metrics['y_test_pred'], residuals, 
                          alpha=0.6, s=80, edgecolors='black')
        axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0, 1].set_xlabel('Predicted Price (tỷ VNĐ)', fontweight='bold', fontsize=11)
        axes[0, 1].set_ylabel('Residuals (tỷ VNĐ)', fontweight='bold', fontsize=11)
        axes[0, 1].set_title('Residual Plot', fontweight='bold', fontsize=12)
        axes[0, 1].grid(alpha=0.3)
        axes[0, 1].tick_params(labelsize=9)
        
        # 3. Feature Importance
        importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        axes[1, 0].barh(range(len(importance)), importance['Importance'], 
                       color='lightgreen', edgecolor='black', alpha=0.7)
        axes[1, 0].set_yticks(range(len(importance)))
        axes[1, 0].set_yticklabels(importance['Feature'], fontsize=10)
        axes[1, 0].set_xlabel('Importance', fontweight='bold', fontsize=11)
        axes[1, 0].set_title('Feature Importance', fontweight='bold', fontsize=12)
        axes[1, 0].grid(axis='x', alpha=0.3)
        axes[1, 0].tick_params(axis='x', labelsize=9)
        
        # 4. Metrics comparison
        metrics_names = ['MAE\n(tỷ VNĐ)', 'RMSE\n(tỷ VNĐ)', 'R²', 'MAPE\n(%)']
        train_vals = [self.metrics['train_mae'], self.metrics['train_rmse'], 
                     self.metrics['train_r2'], self.metrics['train_mape']]
        test_vals = [self.metrics['test_mae'], self.metrics['test_rmse'],
                    self.metrics['test_r2'], self.metrics['test_mape']]
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        bars1 = axes[1, 1].bar(x - width/2, train_vals, width, label='Train', 
                              color='skyblue', edgecolor='black', alpha=0.7)
        bars2 = axes[1, 1].bar(x + width/2, test_vals, width, label='Test',
                              color='lightcoral', edgecolor='black', alpha=0.7)
        
        # Thêm giá trị trên cột
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                               f'{height:.2f}',
                               ha='center', va='bottom', fontsize=8)
        
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(metrics_names, fontsize=10)
        axes[1, 1].set_title('Metrics Comparison', fontweight='bold', fontsize=12)
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(axis='y', alpha=0.3)
        axes[1, 1].tick_params(axis='y', labelsize=9)
        
        plt.suptitle('RANDOM FOREST REGRESSION - EVALUATION RESULTS', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        # Tăng khoảng cách giữa các subplot
        plt.tight_layout(rect=[0, 0, 1, 0.99])
        
        filepath = os.path.join(output_dir, 'model_evaluation.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu biểu đồ: {filepath}")
        
        # QUAN TRỌNG: Đóng figure để không block
        plt.close(fig)
        print("✓ Đã đóng cửa sổ biểu đồ")
        
        # Không dùng plt.show() để tránh block chương trình


# ============================================================================
# PHẦN 4: DỰ ĐOÁN TƯƠNG TÁC
# ============================================================================

class PricePredictor:
    """Class dự đoán giá tương tác"""
    
    def __init__(self, model, label_encoders, feature_names, feature_info):
        self.model = model
        self.label_encoders = label_encoders
        self.feature_names = feature_names
        self.feature_info = feature_info
        
    def show_instructions(self):
        """Hiển thị hướng dẫn nhập liệu"""
        print("\n" + "="*80)
        print("📋 HƯỚNG DẪN NHẬP THÔNG TIN")
        print("="*80)
        
        for feature in self.feature_names:
            info = self.feature_info.get(feature, {})
            
            if info.get('type') == 'numeric':
                print(f"\n🔢 {feature}:")
                print(f"   Khoảng: {info['min']:.1f} - {info['max']:.1f}")
                print(f"   Trung bình: {info['mean']:.1f}")
            elif info.get('type') == 'categorical':
                print(f"\n📝 {feature}:")
                values = info['unique']
                if len(values) <= 10:
                    for i, val in enumerate(values, 1):
                        print(f"   {i}. {val}")
                else:
                    print(f"   Top 10: {', '.join(str(v) for v in values[:10])}")
                    print(f"   ... và {len(values)-10} giá trị khác")
        
        print("\n" + "="*80)
    
    def get_user_input(self):
        """Nhập thông tin từ người dùng"""
        print("\n" + "="*80)
        print("✏️ NHẬP THÔNG TIN NHÀ")
        print("="*80)
        
        input_data = {}
        
        for feature in self.feature_names:
            info = self.feature_info.get(feature, {})
            
            while True:
                try:
                    if info.get('type') == 'numeric':
                        value = float(input(f"\n{feature} ({info['min']:.1f}-{info['max']:.1f}): "))
                        input_data[feature] = value
                        break
                    else:
                        print(f"\n{feature} - Chọn từ: {', '.join(str(v) for v in info['unique'][:5])}...")
                        value = input(f"{feature}: ")
                        input_data[feature] = value
                        break
                except ValueError:
                    print("❌ Giá trị không hợp lệ! Vui lòng nhập lại.")
                except KeyboardInterrupt:
                    print("\n\n👋 Đã hủy nhập liệu.")
                    return None
        
        return input_data
    
    def predict(self, input_data):
        """Dự đoán giá từ input data"""
        # Tạo DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Encode categorical variables
        for col in input_df.columns:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                try:
                    input_df[col] = le.transform(input_df[col].astype(str))
                except ValueError:
                    print(f"⚠️ Giá trị '{input_df[col].values[0]}' không có trong dữ liệu train")
                    print(f"   Sử dụng giá trị mặc định: {le.classes_[0]}")
                    input_df[col] = le.transform([le.classes_[0]])[0]
        
        # Đảm bảo đúng thứ tự cột
        input_df = input_df[self.feature_names]
        
        # Dự đoán
        predicted_price = self.model.predict(input_df)[0]
        
        return predicted_price
    
    def display_prediction(self, input_data, predicted_price):
        """Hiển thị kết quả dự đoán"""
        print("\n" + "="*80)
        print("💰 KẾT QUẢ DỰ ĐOÁN")
        print("="*80)
        
        print("\n🏠 THÔNG TIN NHÀ:")
        for key, value in input_data.items():
            print(f"   • {key}: {value}")
        
        print(f"\n💵 GIÁ DỰ ĐOÁN: {predicted_price:.2f} tỷ VNĐ")
        print(f"            = {predicted_price*1000:.0f} triệu VNĐ")
        print(f"            = {predicted_price*1000000000:,.0f} VNĐ")
        
        print("\n⚠️ LƯU Ý: Đây chỉ là giá dự đoán tham khảo dựa trên model.")
        print("="*80)
    
    def interactive_loop(self):
        """Vòng lặp dự đoán tương tác"""
        print("\n" + "🎯"*40)
        print(" "*35 + "HỆ THỐNG DỰ ĐOÁN GIÁ NHÀ")
        print("🎯"*40)
        
        self.show_instructions()
        
        prediction_count = 0
        
        while True:
            print("\n" + "─"*80)
            print("\n🔄 MENU:")
            print("  1. Dự đoán giá nhà mới")
            print("  2. Xem lại hướng dẫn")
            print("  3. Thoát")
            
            choice = input("\nChọn (1/2/3): ").strip()
            
            if choice == '1':
                input_data = self.get_user_input()
                
                if input_data is None:
                    continue
                
                predicted_price = self.predict(input_data)
                self.display_prediction(input_data, predicted_price)
                
                prediction_count += 1
                print(f"\n📊 Đã thực hiện {prediction_count} dự đoán.")
                
            elif choice == '2':
                self.show_instructions()
                
            elif choice == '3':
                print("\n" + "="*80)
                print(f"👋 Cảm ơn bạn đã sử dụng! Đã thực hiện {prediction_count} dự đoán.")
                print("="*80)
                break
                
            else:
                print("❌ Lựa chọn không hợp lệ!")


# ============================================================================
# PHẦN 5: MAIN PROGRAM
# ============================================================================

def main():
    """Hàm chính chạy toàn bộ chương trình"""
    
    print("\n" + "🏠"*40)
    print(" "*20 + "HỆ THỐNG DỰ ĐOÁN GIÁ NHÀ - RANDOM FOREST")
    print(" "*25 + "Đồ án kết môn 2024")
    print("🏠"*40)
    
    # Bước 1: Load và xử lý dữ liệu
    processor = DataProcessor(Config.DATA_PATH)
    
    if not processor.load_data():
        return
    
    processor.check_data_quality()
    X, y = processor.prepare_features()
    feature_info = processor.get_feature_info()
    
    # Bước 2: Train model
    model = HousePriceModel(
        n_estimators=Config.N_ESTIMATORS,
        random_state=Config.RANDOM_STATE
    )
    
    model.split_data(X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE)
    model.train()
    model.evaluate()
    
    # Vẽ biểu đồ
    try:
        model.plot_results(output_dir=Config.OUTPUT_DIR)
    except Exception as e:
        print(f"⚠️ Không thể vẽ biểu đồ: {e}")
    
    # Bước 3: Dự đoán tương tác
    print("\n" + "="*80)
    print("🎯 CHUYỂN SANG CHẾ ĐỘ DỰ ĐOÁN TƯƠNG TÁC")
    print("="*80)
    
    predictor = PricePredictor(
        model=model.model,
        label_encoders=processor.label_encoders,
        feature_names=model.feature_names,
        feature_info=feature_info
    )
    
    # Hỏi có muốn dự đoán không
    choice = input("\nBạn có muốn dự đoán giá nhà? (y/n): ").strip().lower()
    
    if choice == 'y':
        predictor.interactive_loop()
    else:
        print("\n👋 Cảm ơn bạn!")
    
    print("\n" + "="*80)
    print("✅ CHƯƠNG TRÌNH HOÀN TẤT!")
    print("="*80)


# ============================================================================
# CHẠY CHƯƠNG TRÌNH
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n" + "="*80)
        print("👋 Chương trình đã bị dừng bởi người dùng.")
        print("="*80)
    except Exception as e:
        print("\n" + "="*80)
        print(f"❌ LỖI: {e}")
        print("="*80)
        import traceback
        traceback.print_exc()