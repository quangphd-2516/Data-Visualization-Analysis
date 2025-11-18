"""
Module phân tích thống kê mô tả dữ liệu
"""

import pandas as pd
import numpy as np
from scipy import stats


class StatisticalAnalyzer:
    """Class chứa các phương thức phân tích thống kê"""
    
    def __init__(self, df):
        """
        Khởi tạo StatisticalAnalyzer
        
        Args:
            df: DataFrame cần phân tích
        """
        self.df = df.copy()
    
    def numeric_summary(self, columns=None):
        """
        Thống kê mô tả cho biến numeric
        
        Args:
            columns: List các cột cần phân tích (None = tất cả numeric columns)
        
        Returns:
            DataFrame với các thống kê
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        summary_stats = []
        
        for col in columns:
            if col in self.df.columns:
                stats_dict = {
                    'Biến': col,
                    'Count': self.df[col].count(),
                    'Mean': self.df[col].mean(),
                    'Median': self.df[col].median(),
                    'Std': self.df[col].std(),
                    'Min': self.df[col].min(),
                    'Q1 (25%)': self.df[col].quantile(0.25),
                    'Q3 (75%)': self.df[col].quantile(0.75),
                    'Max': self.df[col].max(),
                    'Skewness': self.df[col].skew(),
                    'Kurtosis': self.df[col].kurtosis()
                }
                summary_stats.append(stats_dict)
        
        summary_df = pd.DataFrame(summary_stats)
        
        print("\n" + "="*80)
        print("📈 THỐNG KÊ MÔ TẢ - BIẾN NUMERIC")
        print("="*80)
        print(summary_df.to_string(index=False))
        print("="*80 + "\n")
        
        return summary_df
    
    def categorical_summary(self, columns=None, top_n=10):
        """
        Thống kê mô tả cho biến categorical
        
        Args:
            columns: List các cột cần phân tích
            top_n: Số lượng giá trị phổ biến nhất cần hiển thị
        
        Returns:
            Dictionary chứa thống kê cho từng cột
        """
        if columns is None:
            columns = self.df.select_dtypes(include=['object']).columns.tolist()
        
        summaries = {}
        
        print("\n" + "="*80)
        print("📊 THỐNG KÊ MÔ TẢ - BIẾN CATEGORICAL")
        print("="*80)
        
        for col in columns:
            if col in self.df.columns:
                value_counts = self.df[col].value_counts()
                value_percent = self.df[col].value_counts(normalize=True) * 100
                
                summary_df = pd.DataFrame({
                    'Giá trị': value_counts.index[:top_n],
                    'Số lượng': value_counts.values[:top_n],
                    'Tỷ lệ (%)': value_percent.values[:top_n].round(2)
                })
                
                summaries[col] = {
                    'unique_count': self.df[col].nunique(),
                    'most_common': value_counts.index[0],
                    'most_common_count': value_counts.values[0],
                    'top_values': summary_df
                }
                
                print(f"\n🔹 {col.upper()}")
                print(f"Số giá trị unique: {self.df[col].nunique()}")
                print(f"Giá trị phổ biến nhất: {value_counts.index[0]} ({value_counts.values[0]} lần)")
                print(f"\nTop {min(top_n, len(value_counts))} giá trị:")
                print(summary_df.to_string(index=False))
                print("-" * 80)
        
        print("="*80 + "\n")
        
        return summaries
    
    def correlation_analysis(self, columns=None, method='pearson'):
        """
        Phân tích tương quan giữa các biến numeric
        
        Args:
            columns: List các cột cần phân tích
            method: 'pearson', 'spearman', hoặc 'kendall'
        
        Returns:
            DataFrame ma trận tương quan
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        correlation_matrix = self.df[columns].corr(method=method)
        
        print("\n" + "="*80)
        print(f"🔗 MA TRẬN TƯƠNG QUAN ({method.upper()})")
        print("="*80)
        print(correlation_matrix.round(3))
        print("="*80 + "\n")
        
        # Tìm các cặp biến có tương quan cao
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.5:  # Ngưỡng tương quan cao
                    high_corr_pairs.append({
                        'Biến 1': correlation_matrix.columns[i],
                        'Biến 2': correlation_matrix.columns[j],
                        'Tương quan': round(corr_value, 3)
                    })
        
        if high_corr_pairs:
            print("🔍 CÁC CẶP BIẾN CÓ TƯƠNG QUAN CAO (|r| > 0.5):")
            print(pd.DataFrame(high_corr_pairs).to_string(index=False))
            print("\n")
        
        return correlation_matrix
    
    def price_analysis_by_category(self, categorical_col, price_col='price_billion'):
        """
        Phân tích giá theo từng category
        
        Args:
            categorical_col: Tên cột categorical
            price_col: Tên cột giá
        
        Returns:
            DataFrame với thống kê giá theo category
        """
        if categorical_col not in self.df.columns or price_col not in self.df.columns:
            print(f"❌ Không tìm thấy cột {categorical_col} hoặc {price_col}")
            return None
        
        grouped_stats = self.df.groupby(categorical_col)[price_col].agg([
            ('Số lượng', 'count'),
            ('Giá TB', 'mean'),
            ('Giá Min', 'min'),
            ('Giá Max', 'max'),
            ('Giá Median', 'median'),
            ('Std', 'std')
        ]).round(2)
        
        grouped_stats = grouped_stats.sort_values('Giá TB', ascending=False)
        
        print("\n" + "="*80)
        print(f"💰 PHÂN TÍCH GIÁ THEO {categorical_col.upper()}")
        print("="*80)
        print(grouped_stats)
        print("="*80 + "\n")
        
        return grouped_stats
    
    def area_analysis_by_category(self, categorical_col, area_col='area'):
        """
        Phân tích diện tích theo từng category
        
        Args:
            categorical_col: Tên cột categorical
            area_col: Tên cột diện tích
        
        Returns:
            DataFrame với thống kê diện tích theo category
        """
        if categorical_col not in self.df.columns or area_col not in self.df.columns:
            print(f"❌ Không tìm thấy cột {categorical_col} hoặc {area_col}")
            return None
        
        grouped_stats = self.df.groupby(categorical_col)[area_col].agg([
            ('Số lượng', 'count'),
            ('DT TB (m²)', 'mean'),
            ('DT Min (m²)', 'min'),
            ('DT Max (m²)', 'max'),
            ('DT Median (m²)', 'median'),
            ('Std', 'std')
        ]).round(2)
        
        grouped_stats = grouped_stats.sort_values('DT TB (m²)', ascending=False)
        
        print("\n" + "="*80)
        print(f"📐 PHÂN TÍCH DIỆN TÍCH THEO {categorical_col.upper()}")
        print("="*80)
        print(grouped_stats)
        print("="*80 + "\n")
        
        return grouped_stats
    
    def identify_insights(self, price_col='price_billion', area_col='area'):
        """
        Tự động rút ra insights từ dữ liệu
        
        Returns:
            List các insights
        """
        insights = []
        
        print("\n" + "="*80)
        print("💡 INSIGHTS TỰ ĐỘNG")
        print("="*80 + "\n")
        
        # 1. Insight về giá
        if price_col in self.df.columns:
            avg_price = self.df[price_col].mean()
            median_price = self.df[price_col].median()
            
            if median_price < avg_price * 0.8:
                insight = f"📌 Giá trung bình ({avg_price:.2f} tỷ) cao hơn đáng kể so với giá trung vị ({median_price:.2f} tỷ), cho thấy có một số bất động sản giá rất cao kéo trung bình lên."
                insights.append(insight)
                print(insight)
        
        # 2. Insight về city
        if 'city' in self.df.columns and price_col in self.df.columns:
            city_prices = self.df.groupby('city')[price_col].mean().sort_values(ascending=False)
            top_city = city_prices.index[0]
            top_price = city_prices.values[0]
            
            insight = f"📌 {top_city} có giá trung bình cao nhất: {top_price:.2f} tỷ."
            insights.append(insight)
            print(insight)
        
        # 3. Insight về property_type
        if 'property_type' in self.df.columns and price_col in self.df.columns:
            type_prices = self.df.groupby('property_type')[price_col].mean().sort_values(ascending=False)
            expensive_type = type_prices.index[0]
            
            insight = f"📌 Loại BĐS '{expensive_type}' có giá trung bình cao nhất."
            insights.append(insight)
            print(insight)
        
        # 4. Insight về tương quan
        if area_col in self.df.columns and price_col in self.df.columns:
            correlation = self.df[area_col].corr(self.df[price_col])
            
            if abs(correlation) > 0.7:
                insight = f"📌 Có tương quan {'mạnh' if correlation > 0 else 'nghịch'} giữa diện tích và giá (r = {correlation:.3f})."
                insights.append(insight)
                print(insight)
        
        # 5. Insight về số lượng theo city
        if 'city' in self.df.columns:
            city_counts = self.df['city'].value_counts()
            top_city_count = city_counts.index[0]
            
            insight = f"📌 {top_city_count} có số lượng BĐS nhiều nhất ({city_counts.values[0]} bất động sản)."
            insights.append(insight)
            print(insight)
        
        print("\n" + "="*80 + "\n")
        
        return insights
    
    def generate_full_report(self):
        """Tạo báo cáo phân tích đầy đủ"""
        print("\n" + "🎯"*30)
        print(" "*25 + "BÁO CÁO PHÂN TÍCH DỮ LIỆU")
        print("🎯"*30 + "\n")
        
        # 1. Thống kê numeric
        numeric_cols = ['area', 'bedrooms', 'front_width', 'price_billion']
        numeric_summary = self.numeric_summary(numeric_cols)
        
        # 2. Thống kê categorical
        categorical_cols = ['property_type', 'furniture', 'legal_status', 'city', 'district']
        categorical_summary = self.categorical_summary(categorical_cols)
        
        # 3. Tương quan
        correlation_matrix = self.correlation_analysis()
        
        # 4. Phân tích giá theo các category
        if 'city' in self.df.columns:
            self.price_analysis_by_category('city')
        
        if 'property_type' in self.df.columns:
            self.price_analysis_by_category('property_type')
        
        # 5. Rút ra insights
        insights = self.identify_insights()
        
        return {
            'numeric_summary': numeric_summary,
            'categorical_summary': categorical_summary,
            'correlation_matrix': correlation_matrix,
            'insights': insights
        }