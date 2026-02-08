import pandas as pd

# Load dataset
data = pd.read_csv("activity_dataset.csv")

print("Complete Dataset:\n")
print(data)

# Separate features and class
features = data.drop(columns=["Class"])
labels = data["Class"]

# Combine features and class
training_data = features.copy()
training_data["Class"] = labels

# Extract only POSITIVE examples
positive_data = training_data[training_data["Class"] == "Yes"]
positive_data = positive_data.drop(columns=["Class"])

print("\nPositive Examples:\n")
print(positive_data)

# Initialize hypothesis
hypothesis = [None] * positive_data.shape[1]

# Apply Find-S algorithm
for _, row in positive_data.iterrows():
    for i in range(len(hypothesis)):
        if hypothesis[i] is None:
            hypothesis[i] = row.iloc[i]
        elif hypothesis[i] != row.iloc[i]:
            hypothesis[i] = "?"

# Display final hypothesis
print("\nFinal Hypothesis Learned (Find-S Output):\n")
for attr, val in zip(positive_data.columns, hypothesis):
    print(attr, ":", val)