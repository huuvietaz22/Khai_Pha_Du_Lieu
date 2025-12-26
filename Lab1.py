import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Đường dẫn tới file dữ liệu
file_path = 'D:\Khai_Pha_Du_Lieu\\vgsales.csv'

# Đọc file CSV vào một DataFrame
try:
    df_original = pd.read_csv(file_path)
    df = df_original.copy()
    print("Tải dữ liệu thành công!")
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file tại đường dẫn '{file_path}'. Vui lòng kiểm tra lại.")

# Xem 5 dòng đầu tiên
print("5 dòng dữ liệu đầu tiên:")
print(df.head())

# Xem kích thước của DataFrame
print(f"\nKích thước của bộ dữ liệu (số dòng, số cột): {df.shape}")

# Xem thông tin tổng quan
print("\nThông tin tổng quan về DataFrame:")
df.info()

# Xem thống kê mô tả
print("\nThống kê mô tả:")
print(df.describe(include='all'))

# Đếm giá trị thiếu
missing_values = df.isnull().sum()
print("\nSố lượng giá trị thiếu trong mỗi cột:")
print(missing_values[missing_values > 0])

# Loại bỏ các hàng thiếu Year hoặc Publisher
df.dropna(subset=['Year', 'Publisher'], inplace=True)

# Kiểm tra lại kích thước
print(f"\nKích thước mới sau khi xóa giá trị thiếu: {df.shape}")

# Chuyển Year sang số nguyên
df['Year'] = df['Year'].astype(int)

# Kiểm tra kiểu dữ liệu
print("\nKiểu dữ liệu sau khi làm sạch:")
print(df.dtypes)

# Đếm số lượng trùng
duplicate_rows = df.duplicated().sum()
print(f"\nSố lượng hàng trùng lặp: {duplicate_rows}")

# Xóa trùng nếu có
if duplicate_rows > 0:
    df.drop_duplicates(inplace=True)
    print("Đã loại bỏ các hàng trùng lặp.")
    print(f"Kích thước cuối cùng: {df.shape}")

# ======= Scatter Plot =======
plt.figure(figsize=(10, 6))

df_sample = df_original.sample(n=min(1000, len(df_original)), random_state=1)

sns.scatterplot(data=df_sample, x='NA_Sales', y='Global_Sales', alpha=0.5)
plt.title('Mối quan hệ giữa Doanh thu Bắc Mỹ và Doanh thu Toàn cầu', fontsize=16)
plt.xlabel('Doanh thu Bắc Mỹ (triệu bản)', fontsize=12)
plt.ylabel('Doanh thu Toàn cầu (triệu bản)', fontsize=12)
plt.show()

# ======= Bar Chart: Top 5 Genres =======
df_cleaned = df_original.dropna(subset=['Year', 'Publisher']).copy()
df_cleaned['Year'] = df_cleaned['Year'].astype(int)

plt.figure(figsize=(10, 6))
df_cleaned['Genre'].value_counts().head(5).plot(
    kind='bar',
    color=sns.color_palette('viridis')
)
plt.title('Top 5 Thể loại Game theo Số lượng', fontsize=16)
plt.xlabel('Thể loại', fontsize=12)
plt.ylabel('Số lượng Game', fontsize=12)
plt.xticks(rotation=45)
plt.show()

# ======= Line Chart: Games per Year =======
games_per_year = df.groupby('Year')['Name'].count()

plt.figure(figsize=(15, 6))
games_per_year.plot(kind='line', marker='o')
plt.title('Số lượng Game Phát hành qua các Năm', fontsize=16)
plt.ylabel('Số lượng Game', fontsize=12)
plt.xlabel('Năm', fontsize=12)
plt.grid(True)
plt.xlim(1980, 2017)
plt.show()

# ======= Boxplot Top 5 Genres =======
top_5_genres = df_cleaned['Genre'].value_counts().head(5).index
df_top_genres = df_cleaned[df_cleaned['Genre'].isin(top_5_genres)]

plt.figure(figsize=(14, 8))
sns.boxplot(
    data=df_top_genres,
    x='Genre',
    y='Global_Sales',
    palette='pastel'
)
plt.title('Phân bố Doanh thu Toàn cầu của Top 5 Thể loại Game', fontsize=16)
plt.xlabel('Thể loại', fontsize=12)
plt.ylabel('Doanh thu Toàn cầu (triệu bản)', fontsize=12)
plt.ylim(0, 10)
plt.show()
