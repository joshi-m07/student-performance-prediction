import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("data.csv")

# Input features and output label
X = data[['study_hours', 'attendance', 'previous_score']]
y = data['final_score']

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
predictions = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, predictions)
print("Model Mean Squared Error:", mse)

# --- User Input Prediction ---
print("\nEnter student details to predict final score:")
study_hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_score = float(input("Previous exam score: "))

new_data = [[study_hours, attendance, previous_score]]
predicted_score = model.predict(new_data)

print("Predicted Final Score:", round(predicted_score[0], 2))
