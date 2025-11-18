"""
Module xử lý và làm sạch dữ liệu nhà đất Việt Nam
"""

import pandas as pd
import numpy as np
from scipy import stats


class DataCleaner:
    """Class chứa các phương thức làm sạch dữ liệu"""
    
    def __init__(self, df):
        """
        Khởi tạo DataCleaner
        
        Args:
            df: DataFrame cần xử lý
        """
        self.df = df.copy()
        self.cleaning_log = []
        
    def log_action(self, message):
        """Ghi log các bước xử lý"""
        self.cleaning_log.append(message)
        print(f"✓ {message}")
    
    def check_missing_values(self):
        """Kiểm tra giá trị thiếu trong dataset"""
        missing = self.df.isnull().sum()
        missing_percent = (missing / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Số lượng thiếu': missing,
            'Tỷ lệ (%)': missing_percent
        })
        
        self.log_action(f"Kiểm tra missing values: {missing.sum()} giá trị thiếu")
        return missing_df[missing_df['Số lượng thiếu'] > 0].sort_values('Số lượng thiếu', ascending=False)
    
    def handle_missing_values(self):
        """Xử lý giá trị thiếu"""
        # Xử lý categorical columns - điền mode
        categorical_cols = ['property_type', 'furniture', 'legal_status']
        for col in categorical_cols:
            if col in self.df.columns and self.df[col].isnull().sum() > 0:
                mode_value = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else 'Unknown'
                self.df[col].fillna(mode_value, inplace=True)
                self.log_action(f"Điền mode cho '{col}': {mode_value}")
        
        # Xử lý numeric columns - điền median
        numeric_cols = ['bedrooms', 'front_width']
        for col in numeric_cols:
            if col in self.df.columns and self.df[col].isnull().sum() > 0:
                median_value = self.df[col].median()
                self.df[col].fillna(median_value, inplace=True)
                self.log_action(f"Điền median cho '{col}': {median_value:.2f}")
        
        # Xử lý location - xóa nếu thiếu (vì quan trọng)
        if 'location' in self.df.columns:
            rows_before = len(self.df)
            self.df.dropna(subset=['location'], inplace=True)
            rows_after = len(self.df)
            if rows_before != rows_after:
                self.log_action(f"Xóa {rows_before - rows_after} dòng thiếu location")
        
        return self.df
    
    def detect_outliers_iqr(self, column, multiplier=1.5):
        """
        Phát hiện outliers sử dụng IQR method
        
        Args:
            column: Tên cột cần kiểm tra
            multiplier: Hệ số nhân IQR (mặc định 1.5)
        
        Returns:
            DataFrame chứa các outliers
        """
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        outliers = self.df[(self.df[column] < lower_bound) | (self.df[column] > upper_bound)]
        
        self.log_action(f"Phát hiện {len(outliers)} outliers trong '{column}' (IQR method)")
        return outliers, lower_bound, upper_bound
    
    def handle_outliers(self, column, method='cap', multiplier=1.5):
        """
        Xử lý outliers
        
        Args:
            column: Tên cột
            method: 'cap' (giới hạn) hoặc 'remove' (xóa)
            multiplier: Hệ số IQR
        """
        outliers, lower_bound, upper_bound = self.detect_outliers_iqr(column, multiplier)
        
        if method == 'cap':
            # Capping: giới hạn giá trị
            self.df[column] = self.df[column].clip(lower=lower_bound, upper=upper_bound)
            self.log_action(f"Capping outliers cho '{column}': [{lower_bound:.2f}, {upper_bound:.2f}]")
        
        elif method == 'remove':
            # Xóa outliers
            rows_before = len(self.df)
            self.df = self.df[(self.df[column] >= lower_bound) & (self.df[column] <= upper_bound)]
            rows_removed = rows_before - len(self.df)
            self.log_action(f"Xóa {rows_removed} outliers từ '{column}'")
        
        return self.df
    
    def normalize_data_types(self):
        """Chuẩn hóa kiểu dữ liệu"""
        # Chuyển numeric columns sang float
        numeric_cols = ['area', 'price_billion', 'bedrooms', 'front_width']
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                self.log_action(f"Chuyển '{col}' sang numeric")
        
        # Chuẩn hóa categorical columns
        categorical_cols = ['property_type', 'furniture', 'legal_status', 'location']
        for col in categorical_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.strip().str.title()
                self.log_action(f"Chuẩn hóa text cho '{col}'")
        
        return self.df
    
    def split_location(self):
        """
        Tách cột location thành district và city
        """
        if 'location' not in self.df.columns:
            self.log_action("Không tìm thấy cột 'location'")
            return self.df
        
        # Danh sách các thành phố lớn
        major_cities = ['Hồ Chí Minh', 'Hà Nội', 'Đà Nẵng', 'Cần Thơ', 
                       'Hải Phòng', 'Nha Trang', 'Huế', 'Vũng Tàu']
        
        def extract_city(location):
            """Trích xuất tên thành phố từ location"""
            location_str = str(location)
            for city in major_cities:
                if city.lower() in location_str.lower():
                    return city
            return 'Khác'
        
        def extract_district(location):
            """Trích xuất quận/huyện từ location"""
            location_str = str(location)
            # Tách theo dấu phẩy
            parts = location_str.split(',')
            if len(parts) > 0:
                return parts[0].strip()
            return location_str
        
        self.df['city'] = self.df['location'].apply(extract_city)
        self.df['district'] = self.df['location'].apply(extract_district)
        
        self.log_action(f"Tách location thành 'city' và 'district'")
        self.log_action(f"Số thành phố: {self.df['city'].nunique()}")
        self.log_action(f"Số quận/huyện: {self.df['district'].nunique()}")
        
        return self.df
    
    def get_cleaned_data(self):
        """Trả về dữ liệu đã làm sạch"""
        return self.df
    
    def get_cleaning_summary(self):
        """Trả về tóm tắt các bước đã thực hiện"""
        return "\n".join(self.cleaning_log)
    
    def save_cleaned_data(self, filepath):
        """Lưu dữ liệu đã làm sạch"""
        self.df.to_csv(filepath, index=False, encoding='utf-8-sig')
        self.log_action(f"Lưu dữ liệu đã xử lý vào: {filepath}")


def load_and_preview_data(filepath):
    """
    Load dữ liệu và hiển thị thông tin cơ bản
    
    Args:
        filepath: Đường dẫn file CSV
    
    Returns:
        DataFrame
    """
    print(f"📂 Đang load dữ liệu từ: {filepath}")
    df = pd.read_csv(filepath)
    
    print("\n" + "="*60)
    print("📊 THÔNG TIN DATASET")
    print("="*60)
    print(f"Số dòng: {len(df)}")
    print(f"Số cột: {len(df.columns)}")
    print(f"\nCác cột: {list(df.columns)}")
    print(f"\nKiểu dữ liệu:\n{df.dtypes}")
    print("\n" + "="*60)
    
    return df