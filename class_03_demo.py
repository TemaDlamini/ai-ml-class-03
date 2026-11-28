# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, mean_absolute_error, root_mean_squared_error)

# %%
data = pd.read_csv('arete_orders.csv')
X = data[['distance_km', 'items', 'peak_hour']]
y = data['late']
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42)
assert set(X_train.index).isdisjoint(X_val.index)
assert set(X_dev.index).isdisjoint(X_test.index)

# %%
def add_features(frame, variant='base'):
    result = frame.copy()
    if variant == 'interaction':
        result['distance_x_peak'] = result['distance_km'] * result['peak_hour']
    elif variant == 'log_distance':
        result['log_distance'] = np.log1p(result['distance_km'])
    elif variant == 'distance_per_item':
        result['distance_per_item'] = result['distance_km'] / result['items']
    return result

def make_model(variant='base'):
    return Pipeline([
        ('features', FunctionTransformer(add_features, kw_args={'variant': variant})),
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('classify', LogisticRegression(max_iter=1000, random_state=42)),
    ])

# %%
model = make_model()
model.fit(X_train, y_train)
predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]
matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
print('Rows = actual [0,1]; columns = predicted [0,1]')
print(matrix)

# %%
def scores(truth, prediction):
    return {
        'accuracy': accuracy_score(truth, prediction),
        'precision': precision_score(truth, prediction, zero_division=0),
        'recall': recall_score(truth, prediction, zero_division=0),
        'f1': f1_score(truth, prediction, zero_division=0),
    }
base = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
validation = scores(y_val, predictions)
validation['roc_auc'] = roc_auc_score(y_val, probabilities)
print('Baseline:', scores(y_val, base.predict(X_val)))
print('Pipeline:', validation)

# %%
threshold_results = []
for threshold in [0.30, 0.50, 0.70]:
    labels = (probabilities >= threshold).astype(int)
    row = {'threshold': threshold, **scores(y_val, labels)}
    row['alerts'] = int(labels.sum())
    threshold_results.append(row)
print(pd.DataFrame(threshold_results).round(3).to_string(index=False))

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
experiments = []
for variant in ['base', 'interaction', 'log_distance', 'distance_per_item']:
    candidate = make_model(variant)
    cv_f1 = cross_val_score(candidate, X_train, y_train, cv=cv, scoring='f1')
    candidate.fit(X_train, y_train)
    row = {'variant': variant,
        'train_f1': f1_score(y_train, candidate.predict(X_train)),
        'val_f1': f1_score(y_val, candidate.predict(X_val)),
        'cv_mean_f1': float(cv_f1.mean()), 'cv_std_f1': float(cv_f1.std())}
    experiments.append(row)
print(pd.DataFrame(experiments).round(3).to_string(index=False))

# %%
# Separate toy regression example: these are delivery DAYS, not binary labels.
actual_days = [2, 4, 6]
predicted_days = [3, 4, 4]
mae = mean_absolute_error(actual_days, predicted_days)
rmse = root_mean_squared_error(actual_days, predicted_days)
print(f'Toy regression: MAE={mae:.3f} days; RMSE={rmse:.3f} days')
print('The final test set has not been evaluated.')
results = {'confusion_matrix':matrix.tolist(), 'validation':validation,
    'baseline':scores(y_val, base.predict(X_val)), 'thresholds':threshold_results,
    'experiments':experiments, 'mae':mae,'rmse':rmse,
    'split':[len(X_train),len(X_val),len(X_test)]}
Path('class-03-results.json').write_text(json.dumps(results,indent=2))
