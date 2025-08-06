import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

def main():
    # 1. Load dataset — update the path to match your actual CSV location
    df = pd.read_csv(r'C:\Users\Asus\Downloads\Dataset .csv')  # Make sure the file path and name are correct!
    
    # 2. Limit size for efficiency (optional, helps RAM)
    if len(df) > 10000:
        df = df.head(10000)

    print("Columns in dataset:")
    print(df.columns.tolist())
    print("\nDataset preview:")
    print(df.head())

    # 3. Drop less useful/high-cardinality columns
    drop_cols = [
        'Restaurant ID', 'Restaurant Name', 'Address', 'Locality',
        'Locality Verbose', 'Rating color', 'Currency', 'Switch to order menu'
    ]
    df = df.drop(columns=drop_cols, errors='ignore')

    # 4. Fill missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna('Unknown')
        else:
            df[col] = df[col].fillna(df[col].median())

    # 5. Group rare cuisines
    cuisine_counts = df['Cuisines'].value_counts()
    rare_cuisines = cuisine_counts[cuisine_counts < 10].index
    df['Cuisines'] = df['Cuisines'].replace(rare_cuisines, 'Other')

    # 6. Label encode categorical features (instead of one-hot for memory saving)
    label_cols = ['City', 'Rating text', 'Has Table booking', 'Has Online delivery', 'Is delivering now']
    for col in label_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    # 7. Prepare features and target
    target_col = 'Cuisines'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Only one-hot encode categorical columns with few unique values
    cat_cols = X.select_dtypes(include=['object']).columns
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Encode target
    le_cuisine = LabelEncoder()
    y_encoded = le_cuisine.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    # Use a simpler Random Forest model to save memory
    clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

    # Print classification report for only test labels that are present
    unique_test_labels = np.unique(y_test)
    print(classification_report(
        y_test,
        y_pred,
        labels=unique_test_labels,
        target_names=le_cuisine.classes_[unique_test_labels]
    ))

    # Feature importance plot (top 10 features)
    importances = clf.feature_importances_
    indices = np.argsort(importances)[-10:]

    plt.figure(figsize=(8, 6))
    plt.title("Top 10 Important Features for Cuisine Classification")
    plt.barh(range(len(indices)), importances[indices], color='skyblue', align='center')
    plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()

