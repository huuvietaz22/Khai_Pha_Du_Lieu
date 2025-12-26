import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


CSV_PATH = r"D:\Khai_Pha_Du_Lieu\Retail.csv"  # <-- SỬA CHO ĐÚNG

print("👉 Đang đọc dữ liệu...")
df = pd.read_csv(CSV_PATH)

print("Số dòng dữ liệu:", len(df))
print(df.head())


print("\n👉 Làm sạch dữ liệu...")

df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

df = df[df["Quantity"] > 0]

df = df.dropna(subset=["Description"])

if "Country" in df.columns:
    df = df[df["Country"] == "United Kingdom"]

print("Còn lại:", len(df))


print("\n👉 Tạo giỏ hàng...")

basket = df.groupby(["InvoiceNo", "Description"])["Quantity"].sum().unstack().fillna(0)

basket = basket.applymap(lambda x: 1 if x > 0 else 0)
basket = basket.astype(bool)

print("Kích thước ma trận:", basket.shape)


print("\n👉 Chạy Apriori...")

frequent_items = apriori(basket, min_support=0.01, use_colnames=True)  # 1% giao dịch

print("Tập mục phổ biến:", len(frequent_items))


rules = association_rules(frequent_items, metric="confidence", min_threshold=0.3)

rules = rules[
    ["antecedents", "consequents", "support", "confidence", "lift"]
].sort_values(by="lift", ascending=False)

print("\n👉 Top 10 luật mạnh nhất:\n")
print(rules.head(10))
