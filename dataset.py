import pandas as pd

df = pd.read_csv(r"D:\user\downloads\Downloads\titanic.csv")
print(df.head())
 # Dataset information
print(df.info())

# Statistical summary
print(df.describe())

# Check missing values
print(df.isnull().sum())
# Fill missing Age values with the mean
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Fill missing Embarked values with the mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop the Cabin column
df.drop("Cabin", axis=1, inplace=True)

# Verify missing values
print(df.isnull().sum())

# Create age groups
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "Young Adult", "Adult", "Senior"]
)

print(df[["Age", "AgeGroup"]].head())
age_survival = df.groupby("AgeGroup")["Survived"].mean() * 100

print(age_survival)

embark_survival = df.groupby("Embarked")["Survived"].mean() * 100

print(embark_survival)

# Create a new column called FamilySize
df["FamilySize"] = df["SibSp"] + df["Parch"]

# Calculate survival rate by family size
family_survival = df.groupby("FamilySize")["Survived"].mean() * 100

# Display the result
print(family_survival)