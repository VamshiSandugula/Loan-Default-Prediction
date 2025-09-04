# Loan Default Prediction Model

A machine learning project that predicts loan defaults using various financial features and XGBoost classification.

## 📊 Project Overview

This project implements a comprehensive loan default prediction system using machine learning techniques. The model analyzes various financial indicators to predict whether a borrower is likely to default on their loan.

## 🚀 Features

- **Data Preprocessing**: Handles missing values, feature scaling, and categorical encoding
- **Feature Engineering**: Creates synthetic features to enhance model performance
- **Model Training**: Uses XGBoost classifier with hyperparameter tuning
- **Model Evaluation**: Comprehensive evaluation metrics including ROC-AUC, confusion matrix, and classification report
- **Visualization**: Generates performance plots and feature importance charts

## 📁 Project Structure

```
Loan Default Prediction/
├── train_model.py              # Main training script
├── Default_Fin.csv            # Dataset
├── model_performance_report.txt # Model evaluation results
├── confusion_matrix.png        # Confusion matrix visualization
├── roc_curve.png              # ROC curve plot
├── feature_importance.png     # Feature importance chart
├── requirements.txt           # Python dependencies
└── README.md                 # Project documentation
```

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/loan-default-prediction.git
cd loan-default-prediction
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## 📈 Usage

Run the main training script:
```bash
python train_model.py
```

The script will:
1. Load and preprocess the data
2. Perform feature engineering
3. Train the XGBoost model
4. Generate performance metrics and visualizations
5. Save results to files

## 📊 Model Performance

The model generates several performance metrics:
- **Accuracy**: Overall prediction accuracy
- **ROC-AUC Score**: Area under the ROC curve
- **Confusion Matrix**: True vs predicted classifications
- **Classification Report**: Precision, recall, and F1-score for each class

## 📋 Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- seaborn

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Note**: This is a demonstration project for educational purposes. The synthetic features are generated for illustration and should be replaced with real data in production environments.

