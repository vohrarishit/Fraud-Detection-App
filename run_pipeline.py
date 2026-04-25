"""
================================================================================
MAIN RUN SCRIPT
================================================================================
Run the complete fraud detection pipeline:
1. Data Preprocessing
2. Model Training
3. Model Evaluation

Usage:
    python run_pipeline.py
================================================================================
"""

import os
import sys

def main():
    print("=" * 70)
    print("FRAUD DETECTION SYSTEM - COMPLETE PIPELINE")
    print("=" * 70)

    # Check for data
    if not os.path.exists('data/creditcard.csv'):
        print("\n" + "!" * 70)
        print("ERROR: Dataset not found!")
        print("!" * 70)
        print("\nPlease download creditcard.csv from Kaggle:")
        print("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("\nPlace the file in the 'data/' folder and run this script again.")
        print("=" * 70)
        return

    # Create output directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    # Step 1: Data Preprocessing
    print("\n" + "=" * 70)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 70)

    from src.data_preprocessing import preprocess_data
    X_train, X_test, y_train, y_test, scaler, smote = preprocess_data()

    # Step 2: Model Training
    print("\n" + "=" * 70)
    print("STEP 2: MODEL TRAINING")
    print("=" * 70)

    from src.model_training import get_models, train_models, save_models

    models = get_models()
    trained_models = train_models(X_train, y_train, models)
    save_models(trained_models)

    # Step 3: Model Evaluation
    print("\n" + "=" * 70)
    print("STEP 3: MODEL EVALUATION")
    print("=" * 70)

    from src.model_evaluation import (
        evaluate_models, plot_confusion_matrices, plot_roc_curves,
        plot_precision_recall_curves, plot_feature_importance,
        plot_model_comparison, explain_accuracy_illusion
    )

    results_df = evaluate_models(trained_models, X_test, y_test)

    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    plot_confusion_matrices(trained_models, X_test, y_test)
    plot_roc_curves(trained_models, X_test, y_test)
    plot_precision_recall_curves(trained_models, X_test, y_test)
    plot_feature_importance(trained_models, X_test.columns)
    plot_model_comparison(results_df)
    explain_accuracy_illusion(y_test, trained_models)

    # Save results
    results_df.to_csv('outputs/model_evaluation_results.csv')

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print("\nResults saved to 'outputs/' directory")
    print("\nTo run the web app:")
    print("  Flask: python web_app/app.py")
    print("  Streamlit: streamlit run streamlit_app.py")


if __name__ == "__main__":
    main()
