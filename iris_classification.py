# ============================================================
#  IRIS FLOWER CLASSIFICATION
#  Internship Task : OIBSIP_MachineLearning_task1
#  Dataset         : Iris.csv
#  Algorithm       : K-Nearest Neighbors (KNN)
# ============================================================

# STEP 1 : Import libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Step 1 - Libraries imported successfully!")


# STEP 2 : Load the dataset
df = pd.read_csv("Iris.csv")
df.drop(columns=['Id'], inplace=True)

print("\nStep 2 - Dataset loaded!")
print(f"Shape : {df.shape[0]} rows x {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head().to_string(index=False))
print("\nFlowers per species:")
print(df['Species'].value_counts().to_string())


# STEP 3 : Preprocess
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = df['Species']

le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("\nStep 3 - Preprocessing done!")
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")


# STEP 4 : Train the model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

print("\nStep 4 - Model trained!")


# STEP 5 : Evaluate the model
y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nStep 5 - Evaluation Results:")
print(f"Accuracy : {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# STEP 6 : Predict a new flower
import pandas as pd

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
)
new_scaled   = scaler.transform(new_flower)
prediction   = model.predict(new_scaled)
pred_species = le.inverse_transform(prediction)[0]

print("\nStep 6 - Predicting a new flower:")
print("Measurements : SepalLength=5.1, SepalWidth=3.5, PetalLength=1.4, PetalWidth=0.2")
print(f"Predicted Species : {pred_species}")
