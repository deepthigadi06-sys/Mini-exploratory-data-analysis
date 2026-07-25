import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load dataset

df = pd.read_csv(r"D:\user\downloads\Downloads\titanic.csv")

# Create Family Size column
df["FamilySize"] = df["SibSp"] + df["Parch"]

# Calculate survival rate
family_survival = df.groupby("FamilySize")["Survived"].mean() * 100

# Plot
plt.figure(figsize=(8,5))
sns.barplot(
    x=family_survival.index,
    y=family_survival.values
)

plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate (%)")
plt.show()

plt.figure(figsize=(8,6))

numeric_df = df.select_dtypes(include=["number"])

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()
plt.figure(figsize=(8,5))

sns.barplot(
    x=family_survival.index,
    y=family_survival.values
)

plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate (%)")

plt.show()
plt.figure(figsize=(8,5))

sns.barplot(
    x=age_survival.index,
    y=age_survival.values
)

plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate (%)")
plt.show()
plt.figure(figsize=(6,5))
# Fill missing Age values
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Create Age Groups
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "Young Adult", "Adult", "Senior"]
)

# Calculate survival rate by age group
age_survival = df.groupby("AgeGroup")["Survived"].mean() * 100

print(age_survival)

sns.barplot(
    x=age_survival.index,
    y=age_survival.values
)

plt.title("Survival Rate by Embarkation Port")
plt.xlabel("Embarkation Port")
plt.ylabel("Survival Rate (%)")

plt.show()
