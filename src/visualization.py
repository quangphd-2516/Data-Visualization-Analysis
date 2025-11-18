"""
Module trực quan hóa dữ liệu
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
import warnings

warnings.filterwarnings('ignore')

# Cấu hình font tiếng Việt
rcParams['font.family'] = 'DejaVu Sans'
rcParams['axes.unicode_minus'] = False

# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")


class DataVisualizer:
    """Class chứa các phương thức trực quan hóa"""
    
    def __init__(self, df, output_dir='outputs/figures'):
        """
        Khởi tạo DataVisualizer
        
        Args:
            df: DataFrame cần vẽ
            output_dir: Thư mục lưu hình ảnh
        """
        self.df = df.copy()
        self.output_dir = output_dir
        
        # Tạo thư mục nếu chưa tồn tại
        import os
        os.makedirs(output_dir, exist_ok=True)
    
    def save_figure(self, filename):
        """Lưu figure hiện tại"""
        filepath = f"{self.output_dir}/{filename}"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu: {filepath}")
    
    # 1. PHÂN PHỐI GIÁ VÀ DIỆN TÍCH
    
    def plot_distribution(self, column, bins=50, kde=True):
        """
        Vẽ histogram và density plot cho một biến
        
        Args:
            column: Tên cột cần vẽ
            bins: Số bins cho histogram
            kde: Có vẽ KDE hay không
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Histogram
        axes[0].hist(self.df[column].dropna(), bins=bins, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'Histogram - {column}')
        axes[0].grid(alpha=0.3)
        
        # Density plot (KDE)
        if kde:
            self.df[column].dropna().plot(kind='density', ax=axes[1], linewidth=2)
            axes[1].set_xlabel(column)
            axes[1].set_ylabel('Density')
            axes[1].set_title(f'Density Plot - {column}')
            axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        self.save_figure(f'distribution_{column}.png')
        plt.show()
    
    def plot_price_area_distributions(self):
        """Vẽ phân phối giá và diện tích"""
        if 'price_billion' in self.df.columns:
            print("\n📊 Vẽ phân phối giá...")
            self.plot_distribution('price_billion')
        
        if 'area' in self.df.columns:
            print("\n📊 Vẽ phân phối diện tích...")
            self.plot_distribution('area')
    
    def plot_boxplot_by_category(self, numeric_col, categorical_col, figsize=(12, 6)):
        """
        Vẽ boxplot cho biến numeric theo category
        
        Args:
            numeric_col: Cột numeric (vd: price_billion)
            categorical_col: Cột category (vd: city)
        """
        plt.figure(figsize=figsize)
        
        # Sắp xếp theo median
        order = self.df.groupby(categorical_col)[numeric_col].median().sort_values(ascending=False).index
        
        sns.boxplot(data=self.df, x=categorical_col, y=numeric_col, order=order)
        plt.xticks(rotation=45, ha='right')
        plt.title(f'{numeric_col} theo {categorical_col}')
        plt.ylabel(numeric_col)
        plt.xlabel(categorical_col)
        plt.tight_layout()
        
        self.save_figure(f'boxplot_{numeric_col}_by_{categorical_col}.png')
        plt.show()
    
    def plot_violin_by_category(self, numeric_col, categorical_col, figsize=(12, 6)):
        """
        Vẽ violin plot cho biến numeric theo category
        
        Args:
            numeric_col: Cột numeric (vd: price_billion)
            categorical_col: Cột category (vd: property_type)
        """
        plt.figure(figsize=figsize)
        
        # Sắp xếp theo median
        order = self.df.groupby(categorical_col)[numeric_col].median().sort_values(ascending=False).index
        
        sns.violinplot(data=self.df, x=categorical_col, y=numeric_col, order=order)
        plt.xticks(rotation=45, ha='right')
        plt.title(f'{numeric_col} theo {categorical_col}')
        plt.ylabel(numeric_col)
        plt.xlabel(categorical_col)
        plt.tight_layout()
        
        self.save_figure(f'violin_{numeric_col}_by_{categorical_col}.png')
        plt.show()
    
    # 2. MỐI QUAN HỆ GIỮA CÁC BIẾN
    
    def plot_scatter(self, x_col, y_col, hue_col=None, figsize=(10, 6)):
        """
        Vẽ scatter plot giữa 2 biến
        
        Args:
            x_col: Biến trục x
            y_col: Biến trục y
            hue_col: Biến phân màu (optional)
        """
        plt.figure(figsize=figsize)
        
        if hue_col:
            sns.scatterplot(data=self.df, x=x_col, y=y_col, hue=hue_col, alpha=0.6, s=50)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            plt.scatter(self.df[x_col], self.df[y_col], alpha=0.6, s=50)
        
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(f'{y_col} vs {x_col}')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        hue_suffix = f'_by_{hue_col}' if hue_col else ''
        self.save_figure(f'scatter_{x_col}_vs_{y_col}{hue_suffix}.png')
        plt.show()
    
    def plot_pairplot(self, columns=None, hue_col=None):
        """
        Vẽ pairplot cho các biến numeric
        
        Args:
            columns: List các cột cần vẽ
            hue_col: Biến phân màu
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()[:5]  # Tối đa 5 cột
        
        print(f"\n📊 Vẽ pairplot cho: {columns}")
        
        if hue_col:
            pairplot = sns.pairplot(self.df[columns + [hue_col]], hue=hue_col, diag_kind='kde', corner=True)
        else:
            pairplot = sns.pairplot(self.df[columns], diag_kind='kde', corner=True)
        
        self.save_figure('pairplot.png')
        plt.show()
    
    # 3. BIỂU ĐỒ CATEGORICAL
    
    def plot_bar_chart(self, categorical_col, top_n=15, figsize=(12, 6)):
        """
        Vẽ bar chart cho biến categorical
        
        Args:
            categorical_col: Tên cột categorical
            top_n: Số lượng giá trị top cần hiển thị
        """
        plt.figure(figsize=figsize)
        
        value_counts = self.df[categorical_col].value_counts().head(top_n)
        
        plt.bar(range(len(value_counts)), value_counts.values, edgecolor='black')
        plt.xticks(range(len(value_counts)), value_counts.index, rotation=45, ha='right')
        plt.xlabel(categorical_col)
        plt.ylabel('Count')
        plt.title(f'Distribution of {categorical_col} (Top {top_n})')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        self.save_figure(f'bar_{categorical_col}.png')
        plt.show()
    
    def plot_pie_chart(self, categorical_col, top_n=10, figsize=(10, 8)):
        """
        Vẽ pie chart cho biến categorical
        
        Args:
            categorical_col: Tên cột categorical
            top_n: Số lượng giá trị top
        """
        plt.figure(figsize=figsize)
        
        value_counts = self.df[categorical_col].value_counts().head(top_n)
        
        # Nếu có nhiều hơn top_n giá trị, nhóm phần còn lại vào "Others"
        if len(self.df[categorical_col].value_counts()) > top_n:
            others_count = self.df[categorical_col].value_counts()[top_n:].sum()
            value_counts['Others'] = others_count
        
        plt.pie(value_counts.values, labels=value_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title(f'Distribution of {categorical_col}')
        plt.axis('equal')
        plt.tight_layout()
        
        self.save_figure(f'pie_{categorical_col}.png')
        plt.show()
    
    def plot_horizontal_bar(self, categorical_col, value_col, agg_func='mean', top_n=15):
        """
        Vẽ horizontal bar chart (thường dùng cho giá theo category)
        
        Args:
            categorical_col: Cột category
            value_col: Cột giá trị numeric
            agg_func: Hàm tổng hợp ('mean', 'median', 'sum')
            top_n: Số lượng top
        """
        plt.figure(figsize=(10, 8))
        
        grouped = self.df.groupby(categorical_col)[value_col].agg(agg_func).sort_values(ascending=True).tail(top_n)
        
        plt.barh(range(len(grouped)), grouped.values, edgecolor='black')
        plt.yticks(range(len(grouped)), grouped.index)
        plt.xlabel(f'{agg_func.capitalize()} {value_col}')
        plt.ylabel(categorical_col)
        plt.title(f'{agg_func.capitalize()} {value_col} by {categorical_col} (Top {top_n})')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        self.save_figure(f'hbar_{agg_func}_{value_col}_by_{categorical_col}.png')
        plt.show()
    
    # 4. HEATMAP TƯƠNG QUAN
    
    def plot_correlation_heatmap(self, columns=None, annot=True, figsize=(10, 8)):
        """
        Vẽ heatmap tương quan
        
        Args:
            columns: List các cột cần vẽ
            annot: Hiển thị giá trị trên heatmap
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        correlation_matrix = self.df[columns].corr()
        
        plt.figure(figsize=figsize)
        sns.heatmap(correlation_matrix, annot=annot, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        
        self.save_figure('heatmap_correlation.png')
        plt.show()
    
    # 5. TẠO TẤT CẢ BIỂU ĐỒ
    
    def create_all_visualizations(self):
        """Tạo tất cả các biểu đồ quan trọng"""
        print("\n" + "🎨"*30)
        print(" "*25 + "BẮT ĐẦU TẠO BIỂU ĐỒ")
        print("🎨"*30 + "\n")
        
        # 1. Phân phối giá và diện tích
        print("\n📊 1. PHÂN PHỐI GIÁ VÀ DIỆN TÍCH")
        print("-" * 60)
        self.plot_price_area_distributions()
        
        # 2. Boxplot giá theo city
        print("\n📊 2. BOXPLOT GIÁ THEO THÀNH PHỐ")
        print("-" * 60)
        if 'city' in self.df.columns and 'price_billion' in self.df.columns:
            self.plot_boxplot_by_category('price_billion', 'city')
        
        # 3. Violin plot giá theo property_type
        print("\n📊 3. VIOLIN PLOT GIÁ THEO LOẠI BẤT ĐỘNG SẢN")
        print("-" * 60)
        if 'property_type' in self.df.columns and 'price_billion' in self.df.columns:
            self.plot_violin_by_category('price_billion', 'property_type')
        
        # 4. Scatter plot area vs price
        print("\n📊 4. SCATTER PLOT DIỆN TÍCH VS GIÁ")
        print("-" * 60)
        if 'area' in self.df.columns and 'price_billion' in self.df.columns:
            hue = 'property_type' if 'property_type' in self.df.columns else None
            self.plot_scatter('area', 'price_billion', hue_col=hue)
        
        # 5. Pairplot
        print("\n📊 5. PAIRPLOT CÁC BIẾN NUMERIC")
        print("-" * 60)
        numeric_cols = ['area', 'bedrooms', 'front_width', 'price_billion']
        available_cols = [col for col in numeric_cols if col in self.df.columns]
        if len(available_cols) >= 2:
            hue = 'property_type' if 'property_type' in self.df.columns else None
            self.plot_pairplot(available_cols, hue_col=hue)
        
        # 6. Bar chart city
        print("\n📊 6. BAR CHART SỐ LƯỢNG THEO THÀNH PHỐ")
        print("-" * 60)
        if 'city' in self.df.columns:
            self.plot_bar_chart('city', top_n=15)
        
        # 7. Bar chart district
        print("\n📊 7. BAR CHART SỐ LƯỢNG THEO QUẬN/HUYỆN")
        print("-" * 60)
        if 'district' in self.df.columns:
            self.plot_bar_chart('district', top_n=20)
        
        # 8. Pie chart property_type
        print("\n📊 8. PIE CHART LOẠI BẤT ĐỘNG SẢN")
        print("-" * 60)
        if 'property_type' in self.df.columns:
            self.plot_pie_chart('property_type')
        
        # 9. Pie chart furniture
        print("\n📊 9. PIE CHART TÌNH TRẠNG NỘI THẤT")
        print("-" * 60)
        if 'furniture' in self.df.columns:
            self.plot_pie_chart('furniture')
        
        # 10. Horizontal bar giá theo city
        print("\n📊 10. HORIZONTAL BAR GIÁ TRUNG BÌNH THEO THÀNH PHỐ")
        print("-" * 60)
        if 'city' in self.df.columns and 'price_billion' in self.df.columns:
            self.plot_horizontal_bar('city', 'price_billion', agg_func='mean')
        
        # 11. Heatmap correlation
        print("\n📊 11. HEATMAP TƯƠNG QUAN")
        print("-" * 60)
        self.plot_correlation_heatmap()
        
        print("\n" + "🎨"*30)
        print(" "*25 + "HOÀN TẤT TẤT CẢ BIỂU ĐỒ")
        print("🎨"*30 + "\n")
        print(f"✅ Tất cả biểu đồ đã được lưu trong: {self.output_dir}/")