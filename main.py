import pandas as pd

# Load the phishing email dataset
data = pd.read_csv("Dataset/Phishing_Email.csv")

# Display dataset information
print("DATASET LOADED SUCCESSFULLY")
print("--------------------------------")

print("Dataset Shape:", data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nFirst 5 Records:")
print(data.head())

print("\nDataset Information:")
print(data.info())
# Check email category distribution
print("\nEmail Category Distribution:")
print(data["Email Type"].value_counts())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())
# Check email category distribution
print("\nEmail Category Distribution:")
print(data["Email Type"].value_counts())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Data Cleaning

# Remove unnecessary index column
data = data.drop(columns=["Unnamed: 0"])

# Remove rows with missing email text
data = data.dropna(subset=["Email Text"])

# Check cleaned dataset
print("\nCLEANED DATASET")
print("----------------------------")

print("Dataset Shape:", data.shape)

print("\nMissing Values:")
print(data.isnull().sum())

# Check duplicate records

duplicate_count = data.duplicated().sum()

print("\nDUPLICATE RECORDS")
print("----------------------------")
print("Total Duplicate Rows:", duplicate_count)

# Remove duplicate records
data = data.drop_duplicates()

# Check final dataset
print("\nFINAL CLEANED DATASET")
print("----------------------------")

print("Dataset Shape:", data.shape)
print("Duplicate Rows:", data.duplicated().sum())
print("Missing Values:")
print(data.isnull().sum())
# Email category distribution after cleaning

print("\nFINAL EMAIL CATEGORY DISTRIBUTION")
print("--------------------------------")

print(data["Email Type"].value_counts())
# Save cleaned dataset
data.to_csv("Dataset/cleaned_phishing_emails.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Explore cleaned dataset
print("\nSAMPLE EMAIL DATA")
print("----------------------------")
print(data.head(5))

print("\nEMAIL CATEGORY COUNTS")
print("----------------------------")
print(data["Email Type"].value_counts())
import matplotlib.pyplot as plt

# Email Category Distribution
email_counts = data["Email Type"].value_counts()

plt.figure(figsize=(8, 5))
email_counts.plot(kind="bar")

plt.title("Safe vs Phishing Email Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("Reports/email_category_distribution.png")
plt.show()
# Email Category Percentage
email_percentage = data["Email Type"].value_counts(normalize=True) * 100

print("\nEMAIL CATEGORY PERCENTAGE")
print("----------------------------")
print(email_percentage.round(2))
print("\nEMAIL CATEGORY PERCENTAGE")
print("----------------------------")

email_percentage = data["Email Type"].value_counts(normalize=True) * 100

print(email_percentage.round(2))
# Email Category Pie Chart
plt.figure(figsize=(7, 7))

email_counts.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90,
    labels=["Safe Email", "Phishing Email"]
)

plt.title("Email Category Percentage Distribution")
plt.ylabel("")
plt.tight_layout()

plt.savefig("Reports/email_category_pie_chart.png")
plt.show()
import re

# Text Cleaning Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Apply Text Cleaning
data["Cleaned Email"] = data["Email Text"].apply(clean_text)

print("\nTEXT PREPROCESSING")
print("----------------------------")
print(data[["Email Text", "Cleaned Email"]].head(5))
# Convert Email Categories into Numbers
data["Email Label"] = data["Email Type"].map({
    "Safe Email": 0,
    "Phishing Email": 1
})

print("\nEMAIL LABEL ENCODING")
print("----------------------------")
print(data[["Email Type", "Email Label"]].head(10))
from sklearn.model_selection import train_test_split

# Split dataset
X = data["Cleaned Email"]
y = data["Email Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nDATASET SPLIT")
print("----------------------------")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF VECTORIZATION")
print("----------------------------")
print("Training Data Shape:", X_train_tfidf.shape)
print("Testing Data Shape:", X_test_tfidf.shape)
from sklearn.linear_model import LogisticRegression

# Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

print("\nMODEL TRAINING")
print("----------------------------")
print("Logistic Regression Model Trained Successfully!")
from sklearn.metrics import accuracy_score, classification_report

# Make Predictions
y_pred = model.predict(X_test_tfidf)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("----------------------------")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Classification Report
print("\nCLASSIFICATION REPORT")
print("----------------------------")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Safe Email", "Phishing Email"]
))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Generate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Safe Email", "Phishing Email"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("Phishing Email Detection - Confusion Matrix")
plt.tight_layout()

plt.savefig("Reports/confusion_matrix.png")
plt.show()
import joblib

# Save trained model and TF-IDF vectorizer
joblib.dump(model, "Python_Files/phishing_model.pkl")
joblib.dump(tfidf, "Python_Files/tfidf_vectorizer.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")
# Test with a new email
new_email = ["Congratulations! You won a free gift. Click this link to claim your prize now."]

# Clean the email
cleaned_email = [clean_text(new_email[0])]

# Convert text into TF-IDF features
email_features = tfidf.transform(cleaned_email)

# Predict email category
prediction = model.predict(email_features)

print("\nNEW EMAIL PREDICTION")
print("----------------------------")

if prediction[0] == 1:
    print("Result: Phishing Email")
else:
    print("Result: Safe Email")