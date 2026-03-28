import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
file_path = r"C:\Users\JD\Desktop\CODE\dataMan\candy-data.csv"
df = pd.read_csv(file_path)

# Overview of the data structure
print("Dataset Overview:")
print(df.head())
print("\nDataset Info:")
print(df.info())

# Display descriptive statistics for numeric columns
print("\nDescriptive Statistics:")
print(df.describe())

# Detect columns with missing values
missing_values = df.isnull().sum()
missing_percentage = (missing_values / len(df)) * 100

# Display missing values summary
print("\nMissing Values Summary:")
print(pd.DataFrame({'Missing Values': missing_values, 'Percentage': missing_percentage}).sort_values(by='Missing Values', ascending=False))

# Visualize missing data
plt.figure(figsize=(10, 6))
sns.barplot(x=missing_values.index, y=missing_percentage, palette="viridis")
plt.title('Percentage of Missing Values by Column', fontsize=14)
plt.ylabel('Percentage (%)', fontsize=12)
plt.xlabel('Columns', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Heatmap of missing values
plt.figure(figsize=(12, 8))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis", yticklabels=False)
plt.title('Heatmap of Missing Values', fontsize=14)
plt.show()

# Detect outliers using IQR method for numeric columns
print("\nPotential Outliers (IQR Method):")
for column in df.select_dtypes(include=['number']).columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    if not outliers.empty:
        print(f"Column '{column}' has potential outliers:")
        print(outliers[[column]])

# Numeric Columns: Fill missing values with the median
numeric_columns = df.select_dtypes(include=['number']).columns
for col in numeric_columns:
    df[col].fillna(df[col].median(), inplace=True)

# Categorical Columns: Fill missing values with the mode
categorical_columns = df.select_dtypes(include=['object']).columns
for col in categorical_columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Confirm no missing values remain
print("\nRemaining Missing Values After Imputation:")
print(df.isnull().sum())

print("\nSummary of Data Cleaning Process:")
print(f"Total Missing Values Before Imputation: {missing_values.sum()}")
print(f"Total Missing Values After Imputation: {df.isnull().sum().sum()}")
print("\nKey Notes:")
print("- Numeric data was imputed using the median.")
print("- Categorical data was imputed using the mode.")
print("- Visualizations of missing data helped identify patterns.")
