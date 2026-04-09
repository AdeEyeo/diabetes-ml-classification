  # initial_model.py
  # AI-generated code (ChatGPT GPT-4o, April 2026)
  # Minimal preprocessing, basic evaluation

  import pandas as pd
  from sklearn.model_selection import train_test_split
  from sklearn.linear_model import LogisticRegression
  from sklearn.metrics import accuracy_score, confusion_matrix

  # Load dataset
  df = pd.read_csv('data/diabetes.csv')

  # Define features and target
  X = df.drop('Outcome', axis=1)
  y = df['Outcome']

  # Split data into training and testing sets
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

  # Initialise and train logistic regression model
  model = LogisticRegression()
  model.fit(X_train, y_train)

  # Make predictions and evaluate
  y_pred = model.predict(X_test)
  print("Accuracy:", accuracy_score(y_test, y_pred))
  print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))