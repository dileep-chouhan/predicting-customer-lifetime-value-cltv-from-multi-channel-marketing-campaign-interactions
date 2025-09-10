import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_customers = 500
data = {
    'CustomerID': range(1, num_customers + 1),
    'EmailCampaignEngagement': np.random.randint(0, 10, size=num_customers),  # 0-9 engagement score
    'SocialMediaCampaignEngagement': np.random.randint(0, 10, size=num_customers),
    'PaidSearchCampaignEngagement': np.random.randint(0, 10, size=num_customers),
    'TotalSpend': np.random.randint(10, 1000, size=num_customers), # Total spending by customer
    'CLTV': np.random.randint(50, 5000, size=num_customers) # Customer Lifetime Value
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering (Not needed for this synthetic data) ---
# In a real-world scenario, this section would include handling missing values,
# outlier detection, and creating new features from existing ones.
# --- 3. Analysis: Predicting CLTV ---
# Split data into training and testing sets
X = df[['EmailCampaignEngagement', 'SocialMediaCampaignEngagement', 'PaidSearchCampaignEngagement', 'TotalSpend']]
y = df['CLTV']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)
# Make predictions on the test set
y_pred = model.predict(X_test)
# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")
# --- 4. Visualization ---
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual CLTV")
plt.ylabel("Predicted CLTV")
plt.title("Actual vs. Predicted CLTV")
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--') #Line of perfect prediction
plt.grid(True)
plt.tight_layout()
# Save the plot to a file
output_filename = 'cltv_prediction.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Further analysis could involve segmenting customers based on CLTV or engagement scores,
#and visualizing the relationships between different marketing channels and CLTV.