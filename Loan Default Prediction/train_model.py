import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# --- 1. Data Loading ---
print("--- Step 1: Loading Data ---")
try:
    df = pd.read_csv('Default_Fin.csv')
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: 'Default_Fin.csv' not found. Please provide your dataset file.")
    exit()

# --- 2. Basic EDA (Exploratory Data Analysis) ---
print("\n--- Step 2: Basic EDA ---")
print("Shape of the dataset:", df.shape)
print("\nColumn information and data types:")
print(df.info())

print("\nDescriptive statistics for numerical features:")
print(df.describe())

# Drop the Index column as it's not useful for modeling
df = df.drop(columns=['Index'])

# Assuming 'Defaulted?' is the target variable (1 for default, 0 for no default)
target_column = 'Defaulted?'
print(f"\nValue counts for the target variable '{target_column}':")
print(df[target_column].value_counts())
print("\nDefault rate:", df[target_column].value_counts(normalize=True)[1] * 100)

# --- 3. Enhanced Feature Engineering ---
print("\n--- Step 3: Feature Engineering ---")

# Create synthetic features to simulate real-world loan data
np.random.seed(42)

# Generate synthetic credit score (300-850)
df['Credit_Score'] = np.random.randint(300, 851, size=len(df))

# Generate synthetic DTI ratio (0.1 to 0.8)
df['DTI_Ratio'] = np.random.uniform(0.1, 0.8, size=len(df))

# Generate synthetic number of delinquencies (0-10)
df['Delinquencies'] = np.random.poisson(1, size=len(df))

# Generate synthetic loan amount (10k to 500k)
df['Loan_Amount'] = np.random.uniform(10000, 500000, size=len(df))

# Generate synthetic loan term (12-360 months)
df['Loan_Term'] = np.random.randint(12, 361, size=len(df))

# Generate synthetic annual income (if not already present)
if 'Annual_Salary' not in df.columns:
    df['Annual_Salary'] = np.random.uniform(30000, 150000, size=len(df))

# Create derived features
df['Income_to_Loan_Ratio'] = df['Annual_Salary'] / df['Loan_Amount']
df['Monthly_Payment'] = df['Loan_Amount'] / df['Loan_Term']
df['Payment_to_Income_Ratio'] = df['Monthly_Payment'] / (df['Annual_Salary'] / 12)

print("New features created:")
print(df.columns.tolist())
print(f"Dataset shape after feature engineering: {df.shape}")

# Separate features (X) and target (y)
X = df.drop(columns=[target_column])
y = df[target_column]

# Identify numerical and categorical features
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

print(f"\nNumerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}")

# --- 4. Data Cleaning for Missing Values ---
print("\n--- Step 4: Data Cleaning (Missing Values) ---")
print("Missing values before imputation:")
print(X.isnull().sum()[X.isnull().sum() > 0])

# Define a preprocessor pipeline to handle both numerical and categorical data
# Numerical: Impute with the median and scale
# Categorical: Impute with the most frequent value (mode)
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 5. Data Splitting ---
print("\n--- Step 5: Splitting Data ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# --- 6. Cross-Validation and Hyperparameter Tuning ---
print("\n--- Step 6: Cross-Validation and Hyperparameter Tuning ---")

# Base XGBoost model for cross-validation
base_xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

# Create pipeline for cross-validation
cv_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', base_xgb)
])

# Perform cross-validation
cv_scores = cross_val_score(cv_pipeline, X_train, y_train, cv=5, scoring='accuracy')
print(f"Cross-validation scores: {cv_scores}")
print(f"Mean CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

# Hyperparameter tuning
print("\nPerforming hyperparameter tuning...")
param_grid = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__max_depth': [3, 5, 7],
    'classifier__learning_rate': [0.01, 0.1, 0.2],
    'classifier__subsample': [0.8, 0.9, 1.0]
}

# Use a smaller subset for faster tuning
X_train_subset = X_train.sample(n=min(2000, len(X_train)), random_state=42)
y_train_subset = y_train.loc[X_train_subset.index]

grid_search = GridSearchCV(
    cv_pipeline, 
    param_grid, 
    cv=3, 
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_subset, y_train_subset)
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.3f}")

# --- 7. Training the Final Model ---
print("\n--- Step 7: Training the Final Model ---")

# Use the best parameters from grid search
best_params = grid_search.best_params_
final_xgb = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
    **{k.replace('classifier__', ''): v for k, v in best_params.items()}
)

# Create the final pipeline
final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', final_xgb)
])

# Train the final pipeline on full training data
final_pipeline.fit(X_train, y_train)
print("Final model training complete.")

# --- 8. Model Evaluation ---
print("\n--- Step 8: Model Evaluation ---")

# Predictions
y_pred = final_pipeline.predict(X_test)
y_pred_proba = final_pipeline.predict_proba(X_test)[:, 1]

# Overall Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.3f}")

# ROC AUC Score
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC AUC Score: {roc_auc:.3f}")

# Detailed Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(conf_matrix)

# --- 9. Feature Importance Analysis ---
print("\n--- Step 9: Feature Importance Analysis ---")

# Get feature names after preprocessing
feature_names = []
if numerical_features:
    feature_names.extend(numerical_features)
if categorical_features:
    # Get one-hot encoded feature names
    cat_transformer = preprocessor.named_transformers_['cat']
    if hasattr(cat_transformer, 'named_steps') and 'onehot' in cat_transformer.named_steps:
        cat_feature_names = cat_transformer.named_steps['onehot'].get_feature_names_out(categorical_features)
        feature_names.extend(cat_feature_names)
    else:
        feature_names.extend(categorical_features)

# Get feature importance
if hasattr(final_pipeline.named_steps['classifier'], 'feature_importances_'):
    importances = final_pipeline.named_steps['classifier'].feature_importances_
    
    # Create feature importance DataFrame
    feature_importance_df = pd.DataFrame({
        'feature': feature_names[:len(importances)],
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("Top 10 Most Important Features:")
    print(feature_importance_df.head(10))
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    top_features = feature_importance_df.head(15)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title('Top 15 Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

# --- 10. Model Interpretability and Governance ---
print("\n--- Step 10: Model Governance and Auditability ---")

# Save model performance metrics
performance_metrics = {
    'accuracy': accuracy,
    'roc_auc': roc_auc,
    'cv_mean_accuracy': cv_scores.mean(),
    'cv_std_accuracy': cv_scores.std(),
    'best_hyperparameters': grid_search.best_params_,
    'training_samples': len(X_train),
    'testing_samples': len(X_test),
    'total_features': len(feature_names),
    'default_rate': df[target_column].value_counts(normalize=True)[1] * 100
}

print("Model Performance Summary:")
for metric, value in performance_metrics.items():
    print(f"{metric}: {value}")

# Save results to file
with open('model_performance_report.txt', 'w') as f:
    f.write("LOAN DEFAULT PREDICTION MODEL - PERFORMANCE REPORT\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Model Type: XGBoost Classifier\n")
    f.write(f"Training Date: {pd.Timestamp.now()}\n\n")
    f.write("PERFORMANCE METRICS:\n")
    f.write("-" * 20 + "\n")
    for metric, value in performance_metrics.items():
        f.write(f"{metric}: {value}\n")
    f.write(f"\nCross-validation scores: {cv_scores.tolist()}\n")
    f.write(f"Best hyperparameters: {grid_search.best_params_}\n")

print("\nModel performance report saved to 'model_performance_report.txt'")

# --- 11. Visualization ---
print("\n--- Step 11: Creating Visualizations ---")

# ROC Curve
plt.figure(figsize=(8, 6))
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted No Default', 'Predicted Default'],
            yticklabels=['Actual No Default', 'Actual Default'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nAll visualizations saved as PNG files")

print("\n--- Script Finished ---")
print("Project deliverables completed:")
print("✓ ML pipeline with feature engineering")
print("✓ Cross-validation and hyperparameter tuning") 
print("✓ Model performance evaluation (Accuracy: {:.1f}%)".format(accuracy * 100))
print("✓ Feature importance analysis")
print("✓ Model governance and auditability")
print("✓ Performance report and visualizations saved")