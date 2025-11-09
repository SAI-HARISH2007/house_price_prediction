# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\saiha\OneDrive\Desktop\Harish\CODES\python\ML\house_price_prediction\Hyderbad_House_price.csv")

print(f"📊 Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print("\n🔍 First look at the data:")
print(df.head())

# Data Quality Checks
print("\n📋 Data Info:")
print(df.info())
print("\n❓ Missing Values:")
print(df.isnull().sum())

# Drop unnecessary column
df.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')

# Enhanced feature engineering from title
def extract_property_features(title):
    """Extract BHK and Property Type from title with better error handling"""
    if pd.isna(title):
        return 0, 'Unknown'
    
    title_str = str(title).upper()
    
    # Extract BHK - look for patterns like "2 BHK", "3BHK", "2 Bedroom"
    bhk_match = None
    for pattern in [r'(\d+)\s*BHK', r'(\d+)\s*BED', r'(\d+)\s*BEDROOM']:
        match = pd.Series([title]).str.extract(pattern, flags=re.IGNORECASE)[0]
        if not match.isna().all():
            bhk_match = match[0]
            break
    
    bhk = float(bhk_match) if bhk_match and bhk_match.isdigit() else 0
    
    # Extract property type - remove BHK pattern and clean up
    property_type = title
    for pattern in [r'\d+\s*BHK\s*', r'\d+\s*BED\s*', r'\d+\s*BEDROOM\s*']:
        property_type = pd.Series([property_type]).str.replace(pattern, '', regex=True, flags=re.IGNORECASE)[0]
    
    property_type = str(property_type).strip()
    if property_type == '':
        property_type = 'Apartment'  # Default assumption
    
    return bhk, property_type

# Apply feature engineering
import re
df[['BHK', 'Property_Type']] = df['title'].apply(
    lambda x: pd.Series(extract_property_features(x))
)

# Drop title column
df.drop(columns=['title'], inplace=True)

print(f"\n🏠 Property Types extracted: {df['Property_Type'].value_counts().to_dict()}")

# Handle outliers in numerical columns
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

print(f"📈 Data shape before outlier removal: {df.shape}")
for col in ['rate_persqft', 'area_insqft', 'price(L)']:
    df = remove_outliers(df, col)
print(f"📉 Data shape after outlier removal: {df.shape}")

# Encode categorical columns with error handling
le_location = LabelEncoder()
le_building_status = LabelEncoder()
le_property_type = LabelEncoder()

df['location'] = le_location.fit_transform(df['location'])
df['building_status'] = le_building_status.fit_transform(df['building_status'])
df['Property_Type'] = le_property_type.fit_transform(df['Property_Type'])

# Save label encoders and their classes for the app
encoder_artifacts = {
    'le_location': le_location,
    'le_building_status': le_building_status, 
    'le_property_type': le_property_type,
    'location_classes': le_location.classes_.tolist(),
    'building_status_classes': le_building_status.classes_.tolist(),
    'property_type_classes': le_property_type.classes_.tolist()
}

joblib.dump(encoder_artifacts, "encoders.pkl")

# Define features and target
feature_columns = ['location', 'rate_persqft', 'area_insqft', 'building_status', 'BHK', 'Property_Type']
X = df[feature_columns]
y = df['price(L)']

print(f"\n🎯 Features used: {feature_columns}")
print(f"📊 Target variable: price(L)")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df['location']  # Stratify by location for better distribution
)

print(f"\n📚 Training set: {X_train.shape[0]} samples")
print(f"🧪 Test set: {X_test.shape[0]} samples")

# Train Random Forest model with hyperparameters
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

print("\n🔄 Training model...")
model.fit(X_train, y_train)

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📊 Feature Importance:")
print(feature_importance)

# Evaluate
y_pred = model.predict(X_test)

print("\n✅ Model Performance:")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"MAE: ₹{mean_absolute_error(y_test, y_pred):.2f} Lakhs")
print(f"RMSE: ₹{np.sqrt(mean_squared_error(y_test, y_pred)):.2f} Lakhs")

# Save model
model_artifacts = {
    'model': model,
    'feature_columns': feature_columns,
    'feature_importance': feature_importance
}

joblib.dump(model_artifacts, "house_price_model.pkl")
print("\n💾 Model saved successfully as house_price_model.pkl")

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Feature Importance')
plt.title('Random Forest Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("📈 Feature importance plot saved as 'feature_importance.png'")