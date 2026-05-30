import pandas as pd
import joblib
from sqlalchemy import create_engine
from urllib.parse import quote_plus
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

# =====================
# CONNECT KE DATABASE
# =====================
password = quote_plus("kelinci1")
engine = create_engine(f'postgresql://postgres:{password}@localhost:5432/dvdrental')

# =====================
# LOAD DATA DARI OLAP
# =====================
df = pd.read_sql("SELECT * FROM customer_retention_olap", engine)

# =====================
# FEATURE ENGINEERING
# tambah fitur baru dari data yang sudah ada
# =====================
# Konversi last_rental_date ke datetime
df['last_rental_date'] = pd.to_datetime(df['last_rental_date'])
max_date = df['last_rental_date'].max()

# Fitur baru: berapa hari sejak rental terakhir
df['days_since_last_rental'] = (max_date - df['last_rental_date']).dt.days

# Fitur baru: rata-rata rental per bulan
df['rental_per_month'] = df['total_rental'] / 12

print("Data loaded:", df.shape)
print("\nLabel distribution:")
print(df['is_retained'].value_counts())

# =====================
# FEATURES & TARGET
# pakai fitur yang lebih lengkap
# =====================
X = df[[
    'store_id',
    'active',
    'total_rental',
    'total_payment',
    'payment_count',
    'average_payment',
    'rental_per_month'         # ← fitur baru
]]
y = df['is_retained']

# =====================
# TRAIN MODEL
# =====================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# =====================
# EVALUASI MODEL
# =====================
y_pred = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance
print("\nFeature Importance:")
for feat, imp in sorted(zip(X.columns, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat}: {imp:.4f}")

# =====================
# SAVE MODEL
# =====================
joblib.dump(model, 'customer_retention_model.pkl')
print("\nModel saved as customer_retention_model.pkl")