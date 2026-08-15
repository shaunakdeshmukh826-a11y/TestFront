import pandas as pd 
import numpy as mp
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,f1_score,recall_score

df=pd.read_csv(r"C:\Users\user\OneDrive\Desktop\Dataset\feature_dataset.csv")

df.isnull().sum()[df.isnull().sum()>0]
df.duplicated().sum()

plt.figure(figsize=(6, 4))
sns.countplot(x='complexity_name', data=df, palette=['steelblue', 'crimson'])
plt.title('Class Distribution (0=Simple, 1=Moderate, 2=Complex)', fontsize=13)
plt.xticks([0, 1, 2], ['Simple', 'Moderate','Complex'])
plt.ylabel('Count')
plt.tight_layout()
plt.show()

df.shape

df.complexity_name.value_counts()

x = df.drop(
    ['record_id', 'complexity_class', 'complexity_name'],
    axis=1
)

y = df['complexity_name']

x_train, x_test, y_train, y_test= train_test_split(x,y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,)
rf.fit(x_train,y_train)

pred_test=rf.predict(x_test)
pred_train =rf.predict(x_train)
y_pred = rf.predict(x_test)

train_acc = accuracy_score(y_train, pred_train)
train_prec = precision_score(y_train, pred_train, average="weighted")
train_rec = recall_score(y_train, pred_train, average="weighted")
train_f1 = f1_score(y_train, pred_train, average="weighted")

test_acc = accuracy_score(y_test, pred_test)
test_prec = precision_score(y_test, pred_test, average="weighted")
test_rec = recall_score(y_test, pred_test, average="weighted")
test_f1 = f1_score(y_test, pred_test, average="weighted")

print("=" * 50)
print(f"{'Metric':<12}{'Train':>10}{'Test':>10}{'Gap':>10}")
print("=" * 50)
for name, tr, te in [
    ("Accuracy", train_acc, test_acc),
    ("Precision", train_prec, test_prec),
    ("Recall", train_rec, test_rec),
    ("F1-score", train_f1, test_f1),
    ]:
    gap = tr - te
    print(f"{name:<12}{tr:>10.4f}{te:>10.4f}{gap:>10.4f}")
print("=" * 50)

from sklearn.metrics import confusion_matrix, classification_report

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

import pandas as pd

importance = pd.Series(
    rf.feature_importances_,
    index=x.columns
).sort_values(ascending=False)

print(importance)

import joblib

joblib.dump(rf, "codeaid_complexity_model.pkl")

joblib.dump(list(x.columns), "feature_columns.pkl")