import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score



# Load the dataset
df = pd.read_csv("data/placement.csv")

# Show first 5 rows
print(df.head())

# Display column names
print("\nColumn Names:")
print(df.columns)

# Drop StudentID as it has no predictive value
df = df.drop(columns=['StudentID'])

print("\nPlacement Status Count:")
print(df['PlacementStatus'].value_counts())

# Convert PlacementStatus to numerical values
df['PlacementStatus'] = df['PlacementStatus'].map({
    'Placed': 1,
    'NotPlaced': 0
})

# Encode categorical features
df['ExtracurricularActivities'] = df['ExtracurricularActivities'].map({
    'Yes': 1,
    'No': 0
})

df['PlacementTraining'] = df['PlacementTraining'].map({
    'Yes': 1,
    'No': 0
})

print("\nPlacement Status after encoding:")
print(df['PlacementStatus'].value_counts())

plt.figure()
sns.boxplot(x='PlacementStatus', y='CGPA', data=df)
plt.xlabel("Placement Status (0 = Not Placed, 1 = Placed)")
plt.ylabel("CGPA")
plt.title("CGPA vs Placement Status")

plt.show(block=False)
plt.pause(3)
plt.close()



plt.figure()
sns.countplot(x='Internships', hue='PlacementStatus', data=df)
plt.xlabel("Number of Internships")
plt.ylabel("Student Count")
plt.title("Internships vs Placement Status")
plt.legend(title="Placement Status", labels=["Not Placed", "Placed"])

plt.show(block=False)
plt.pause(3)
plt.close()

# Separate features and target
X = df.drop(columns=['PlacementStatus'])
y = df['PlacementStatus']

print("\nFeatures used for prediction:")
print(X.columns)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Create and train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

