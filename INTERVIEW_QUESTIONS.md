# Interview Questions - Fraud Detection System

## Table of Contents
1. [Basic Questions](#basic-questions)
2. [Intermediate Questions](#intermediate-questions)
3. [Advanced Questions](#advanced-questions)
4. [Scenario-Based Questions](#scenario-based-questions)
5. [Follow-up Discussion Points](#follow-up-discussion-points)

---

## Basic Questions

### Q1: What is fraud detection and why is it important?

**Answer:**
Fraud detection is the process of identifying unauthorized or malicious activities disguised as legitimate transactions. It uses machine learning and statistical techniques to analyze patterns and flag suspicious activities.

**Why important:**
- Financial loss prevention (billions lost annually to fraud)
- Customer trust and brand reputation
- Regulatory compliance (AML, KYC)
- Operational cost reduction

**Types of fraud:**
- Credit card fraud
- Insurance fraud
- Banking fraud (money laundering, identity theft)
- E-commerce fraud (fake orders, return fraud)

---

### Q2: What is class imbalance and why does it matter for fraud detection?

**Answer:**
Class imbalance occurs when the distribution of classes in a dataset is heavily skewed. In fraud detection, legitimate transactions typically represent 99.8%+ of data, while fraudulent transactions are only ~0.2%.

**Why it matters:**
- A naive model predicting all transactions as legitimate achieves 99.8% accuracy - but catches ZERO fraud
- Standard ML algorithms optimize for overall accuracy, not minority class detection
- The model becomes biased toward the majority class

**Example from our project:**
```
Legitimate: 284,315 (99.83%)
Fraudulent: 492 (0.17%)
Imbalance Ratio: 578:1
```

---

### Q3: What techniques do you use to handle class imbalance?

**Answer:**

**1. SMOTE (Synthetic Minority Over-sampling Technique)**
- Creates synthetic samples for the minority class
- Works by interpolating between minority class samples
- Adds new information rather than just duplicating

**2. Undersampling**
- Removes samples from the majority class
- Risk: may lose important information

**3. Combined (SMOTE + Undersampling)**
- Apply SMOTE then undersample the combined set

**4. Class Weights**
- Give higher weight to minority class in the loss function
- Many sklearn models support `class_weight='balanced'`

**5. Anomaly Detection Approaches**
- Treat fraud detection as anomaly detection
- Use algorithms like Isolation Forest, One-Class SVM

---

### Q4: Explain SMOTE and how it works.

**Answer:**
SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic samples for the minority class.

**Algorithm:**
1. For each minority class sample, find k (usually 5) nearest neighbors
2. Randomly select one or more neighbors
3. Generate synthetic samples along the line connecting the sample and its neighbors

**Code example:**
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

**Advantages:**
- Creates new synthetic samples (adds information)
- Better generalization than simple oversampling
- Reduces overfitting risk

**Limitations:**
- Can create samples on boundary regions
- Doesn't consider neighboring majority class samples
- May generate noise in some cases

---

### Q5: Why is accuracy alone not enough for fraud detection?

**Answer:**
Accuracy alone is misleading for imbalanced datasets because:

**The Accuracy Paradox:**
- Consider a dataset with 99.8% legitimate transactions
- A model predicting ALL as legitimate gets 99.8% accuracy
- But it catches ZERO fraud - completely useless!

**What we really need:**

| Metric | What it measures | Why important |
|--------|-----------------|---------------|
| **Precision** | Of transactions flagged as fraud, how many are actual fraud? | High precision = fewer false alarms (less customer friction) |
| **Recall** | Of actual frauds, how many did we catch? | High recall = catching more fraud (most critical!) |
| **F1-Score** | Harmonic mean of precision and recall | Balances both concerns |
| **ROC-AUC** | Model's ability to distinguish classes | Threshold-independent measure |

**Example:**
```
Naive model (predict all legitimate):
  Accuracy: 99.83%  ← Sounds great!
  Recall: 0%        ← Catches nothing!

Random Forest on our data:
  Accuracy: 99.96%
  Recall: 99.59%    ← Catches almost all fraud
  Precision: 97.43%
```

---

### Q6: What is the difference between precision and recall?

**Answer:**

**Precision = TP / (TP + FP)**
- "Of all the transactions I flagged as fraud, how many are actually fraud?"
- High precision = fewer false alarms
- Cost: Investigating legitimate transactions marked as fraud

**Recall = TP / (TP + FN)**
- "Of all the actual fraud in the data, how many did I catch?"
- High recall = missing fewer frauds
- Cost: May flag more legitimate transactions as fraud

**Trade-off:**
- Increasing recall typically decreases precision (and vice versa)
- The optimal point depends on business requirements
- F1-score balances both

**Fraud Detection Context:**
- Banks often prioritize **recall** (missing fraud is costly)
- But also need **precision** (too many false alarms annoys customers)

---

## Intermediate Questions

### Q7: How would you handle real-time fraud detection?

**Answer:**

**Architecture:**
```
Transaction → Feature Extraction → Model Prediction → Decision Engine → Action
                    ↓                                      ↓
              Pre-computed                        Real-time scoring
              features                             (< 100ms latency)
```

**Key considerations:**

1. **Low Latency**
   - Models must predict in < 100ms
   - Use lightweight models or pre-compute features
   - Consider model compression techniques

2. **Feature Engineering in Real-time**
   - Pre-compute historical features
   - Stream processing (Kafka, Flink)
   - Sliding window calculations

3. **Model Selection**
   - Random Forest and XGBoost work well
   - Can use simpler models for first pass
   - Ensemble for final decision

4. **Threshold Selection**
   - Business-driven (cost of fraud vs cost of false positive)
   - Can be dynamic based on transaction amount

5. **Scaling**
   - Horizontal scaling with load balancer
   - Redis/memcached for feature lookups
   - Batch vs real-time hybrid approach

---

### Q8: How does cross-validation help in model development?

**Answer:**
Cross-validation helps get a more reliable performance estimate by using all data for both training and validation.

**K-Fold Cross-Validation:**
1. Split data into k folds
2. Train on k-1 folds, validate on 1 fold
3. Repeat for each fold
4. Average the results

**Why important:**
- Reduces overfitting risk
- Uses all data (more sample-efficient)
- Gives variance in performance (not just one split)
- Helps compare models fairly

**In our project:**
```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
print(f"ROC-AUC: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
```

**Results from our models:**
| Model | CV ROC-AUC |
|-------|-----------|
| Logistic Regression | 0.979 |
| Decision Tree | 0.998 |
| Random Forest | 0.999 |
| XGBoost | 0.999 |

---

### Q9: What is hyperparameter tuning and why is it important?

**Answer:**
Hyperparameters are settings chosen before training (like tree depth, learning rate). Tuning finds optimal values to maximize performance.

**Common hyperparameters to tune:**

**Random Forest:**
- n_estimators (number of trees)
- max_depth (how deep each tree can go)
- min_samples_split (minimum samples to split a node)

**XGBoost:**
- learning_rate (step size)
- max_depth
- n_estimators
- subsample (fraction of samples used)

**GridSearchCV method:**
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15]
}

grid = GridSearchCV(model, param_grid, cv=3, scoring='roc_auc')
grid.fit(X_train, y_train)
```

**Why important:**
- Default parameters are rarely optimal
- Can significantly improve performance
- But: expensive computationally

---

### Q10: What is the ROC-AUC curve?

**Answer:**
ROC (Receiver Operating Characteristic) curve shows the trade-off between:
- True Positive Rate (Recall) on Y-axis
- False Positive Rate on X-axis

**AUC (Area Under Curve):**
- 0.5 = random model
- 1.0 = perfect model
- Higher is better

**Interpretation:**
- AUC = 0.9 means a randomly chosen positive sample has a higher score than a randomly chosen negative sample 90% of the time
- ROC-AUC is threshold-independent
- Good for comparing models

**Why useful for fraud detection:**
- Shows performance across all thresholds
- Handles class imbalance well
- Model with higher AUC is generally better

---

## Advanced Questions

### Q11: How would you handle concept drift (fraud patterns changing over time)?

**Answer:**
Concept drift occurs when the relationship between features and target changes over time. Fraudsters adapt, so models become stale.

**Detection:**
```python
# Monitor prediction distribution
current_fraud_rate = model.predict_proba(X_recent).mean()
historical_fraud_rate = model.predict_proba(X_historical).mean()

if abs(current_fraud_rate - historical_fraud_rate) > threshold:
    alert("Concept drift detected!")
```

**Solutions:**

1. **Continuous Monitoring**
   - Track prediction distributions
   - Monitor feature drift
   - A/B test old vs new model

2. **Regular Retraining**
   - Scheduled retraining (weekly/monthly)
   - Triggered by drift detection
   - Use recent labeled data

3. **Online Learning**
   - Incrementally update model
   - Algorithms: Hoeffding trees, online gradient descent

4. **Ensemble Approaches**
   - Combine multiple models
   - Weight recent models higher
   - Shadow mode for new models

5. **Feature Engineering for Drift**
   - Add time-based features
   - Rate of change features
   - Seasonal patterns

---

### Q12: Design a production fraud detection system.

**Answer:**

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRAUD DETECTION SYSTEM                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────────────┐   │
│  │           │    │              │    │                     │   │
│  │ Transaction│───▶│ Feature     │───▶│ Model Prediction   │   │
│  │ API       │    │ Engineering  │    │ (< 100ms)           │   │
│  │           │    │              │    │                     │   │
│  └──────────┘    └──────────────┘    └──────────┬──────────┘   │
│                                                   │               │
│                           ┌───────────────────────┼───────────┐   │
│                           │                       ▼           │   │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────────────┐│   │
│  │           │    │              │    │                     ││   │
│  │ Database  │◀───│ Feature      │◀───│ Decision Engine     ││   │
│  │ (Features)│    │ Store        │    │ (Threshold, Rules)  ││   │
│  │           │    │              │    │                     ││   │
│  └──────────┘    └──────────────┘    └──────────┬──────────┘│   │
│                                                   │           │   │
│                           ┌───────────────────────┼───────────┘   │
│                           │                       ▼               │
│                    ┌──────┴──────┐    ┌─────────────────────┐    │
│                    │             │    │                     │    │
│                    │ Action:     │    │ Alert/Block/        │    │
│                    │ APPROVE     │    │ Review               │    │
│                    │ BLOCK       │    │                     │    │
│                    │ REVIEW      │    └─────────────────────┘    │
│                    │             │                                 │
│                    └─────────────┘                                 │
└─────────────────────────────────────────────────────────────────┘

COMPONENTS:
1. API Layer - Receives transactions, returns predictions
2. Feature Engineering - Real-time and batch features
3. ML Models - Random Forest/XGBoost ensemble
4. Decision Engine - Rules + ML hybrid
5. Feature Store - Redis for low-latency lookups
6. Monitoring - Drift detection, metrics

MODEL MANAGEMENT:
- Model registry (MLflow)
- A/B testing framework
- Shadow mode for new models
- Automated retraining pipeline
```

---

### Q13: How would you reduce false positives without increasing false negatives?

**Answer:**
False positives (legitimate transactions flagged as fraud) frustrate customers. False negatives (missed fraud) cost money. Need to balance both.

**Strategies:**

1. **Multi-Model Ensemble**
   - Use multiple models with different strengths
   - Require consensus for blocking
   - Only block if multiple models agree

2. **Contextual Features**
   - User history (velocity, typical amounts)
   - Device fingerprint
   - Location analysis
   - Time patterns

3. **Tiered Approach**
   ```
   Very High Risk (>95% fraud prob) → Auto-block
   High Risk (80-95%) → Review with high priority
   Medium Risk (50-80%) → Review
   Low Risk (<50%) → Auto-approve
   ```

4. **Feedback Loop**
   - Track customer complaints (false positive signal)
   - Use confirmed fraud labels for retraining
   - Adjust threshold based on feedback

5. **Explainability**
   - Use SHAP values to understand why flagged
   - Present reasons to reviewers
   - Rules can be adjusted based on explanations

6. **Customer Communication**
   - Quick resolution for false positives
   - Transparent about why blocked
   - Easy to confirm legitimate transaction

---

### Q14: What metrics would you use to monitor a production model?

**Answer:**

**Model Performance Metrics:**
| Metric | Target | Why |
|--------|--------|-----|
| ROC-AUC | > 0.95 | Overall discriminative ability |
| Precision | > 0.80 | Minimize false alarms |
| Recall | > 0.90 | Catch most fraud |
| F1-Score | > 0.85 | Balance |

**Business Metrics:**
- Fraud capture rate ( % of fraud caught)
- False positive rate (legitimate transactions blocked)
- Review queue size
- Customer complaints

**System Metrics:**
- Prediction latency (< 100ms p99)
- Model throughput (predictions/second)
- Feature availability
- Model staleness

**Drift Detection:**
```python
# Population Stability Index (PSI)
# Monitor feature distribution changes
# Alert if PSI > 0.2

# Also monitor:
- Feature mean/std changes
- Prediction distribution changes
- Fraud rate changes
```

---

### Q15: Explain SHAP values and how they help in fraud detection.

**Answer:**
SHAP (SHapley Additive exPlanations) explains model predictions by computing the contribution of each feature.

**Why useful:**
- Black box models (Random Forest, XGBoost) are hard to interpret
- Regulatory requirements (explainability)
- Debugging model decisions
- Finding new fraud patterns

**How it works:**
```python
import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# For a single prediction
shap.force_plot(explainer.expected_value, shap_values[0], X.iloc[0])
```

**Fraud Detection Application:**
- Identify which features drove a fraud prediction
- Spot unusual patterns in flagged transactions
- Validate model makes sense
- Discover new fraud indicators

**Example output:**
```
Transaction TXN-123 was flagged as fraud (92% fraud probability)

Top contributing factors:
  V14 = -4.5    ████████████████  +0.31  (very negative → fraud)
  V12 = -3.2   █████████████     +0.22
  Amount = $1500  ████████        +0.15  (high amount)
  V17 = 2.1    █████             +0.08
```

---

## Scenario-Based Questions

### Q16: Your model's fraud recall dropped from 95% to 80%. How would you investigate?

**Answer:**

**Step 1: Verify Data Integrity**
- Check for data pipeline issues
- Verify labels are correct
- Look for missing features

**Step 2: Check for Concept Drift**
```python
# Compare recent vs historical fraud patterns
recent_fraud_rate = df_recent['Class'].mean()
historical_fraud_rate = df_historical['Class'].mean()

# Check feature distributions
for col in important_features:
    recent_mean = df_recent[col].mean()
    historical_mean = df_historical[col].mean()
    if abs(recent_mean - historical_mean) > 2 * historical_std:
        print(f"Feature {col} has drifted")
```

**Step 3: Analyze False Negatives**
- Look at fraud cases model now missing
- Identify patterns in missed fraud
- Check if new fraud type emerging

**Step 4: Take Action**
- Retrain model with recent data
- Add new features
- Adjust threshold temporarily
- Ensemble with recent model

---

### Q17: How would you design an experiment to test if a model update improves performance?

**Answer:**

**A/B Testing Framework:**

```
                   ┌──────────────┐
                   │  Transactions │
                   └──────┬───────┘
                          │
            ┌─────────────┴─────────────┐
            ▼                           ▼
    ┌───────────────┐           ┌───────────────┐
    │   Control     │           │    Treatment  │
    │   (Old Model)  │           │   (New Model) │
    └───────┬───────┘           └───────┬───────┘
            │                           │
            ▼                           ▼
    ┌───────────────┐           ┌───────────────┐
    │   Results     │           │   Results     │
    └───────┬───────┘           └───────┬───────┘
            │                           │
            └─────────────┬─────────────┘
                          ▼
                   ┌──────────────┐
                   │  Statistical │
                   │    Analysis  │
                   └──────────────┘
```

**Key considerations:**

1. **Randomization** - Randomly assign transactions to A or B
2. **Sample size** - Enough to detect meaningful difference
3. **Metrics** - Primary: fraud recall, Secondary: false positive rate
4. **Duration** - Long enough to capture patterns (at least one billing cycle)
5. **Guardrails** - Rollback if new model performs significantly worse

**Statistical Test:**
```python
from scipy import stats

# Two-proportion z-test
n_control = 10000
fraud_caught_control = 950
n_treatment = 10000
fraud_caught_treatment = 980

z_stat, p_value = stats.proportions_ztest(
    [fraud_caught_treatment, fraud_caught_control],
    [n_treatment, n_control]
)
```

---

### Q18: How would you handle an imbalanced dataset with multiple fraud types?

**Answer:**

**Problem:** Different fraud types may have different patterns. A single model might excel at one type but fail at another.

**Approaches:**

1. **Hierarchical Classification**
   ```
   Step 1: Is this fraud? (Binary)
   Step 2: What type of fraud? (Multi-class)
   ```

2. **Multi-Task Learning**
   - Single model predicting fraud type and legitimacy
   - Shared features, task-specific outputs

3. **Separate Models per Fraud Type**
   - Expert models for each fraud type
   - Ensemble their predictions

4. **Class-Specific SMOTE**
   - Apply SMOTE separately for each fraud subtype
   - May create overlapping synthetic samples

5. **Cost-Sensitive Learning**
   - Different misclassification costs for different fraud types
   - More expensive fraud = higher weight

---

## Follow-up Discussion Points

### For Your Resume/Project Discussion

When presenting this project, emphasize:

1. **End-to-End Development**
   - "Built a complete ML pipeline from data preprocessing to deployment"

2. **Handling Real Challenges**
   - "Addressed severe class imbalance (578:1 ratio) using SMOTE"
   - "Achieved 99.59% recall while maintaining 97.43% precision"

3. **Model Selection Rationale**
   - "Compared 4 models and selected Random Forest based on precision-recall trade-off"
   - "Used cross-validation to avoid overfitting"

4. **Production Thinking**
   - "Designed for real-time inference (<100ms latency)"
   - "Built Flask and Streamlit interfaces for different use cases"

5. **Metrics Understanding**
   - "Explained why accuracy is misleading for imbalanced data"
   - "Tracked multiple metrics (precision, recall, F1, AUC)"

### Questions to Ask Interviewers

1. "How do you currently handle false positives?"
2. "What's the approximate cost ratio of false positive to false negative?"
3. "How often do you retrain models?"
4. "Do you use rules-based systems alongside ML?"
5. "What's the typical latency requirement for predictions?"
