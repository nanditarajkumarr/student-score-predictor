from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load dataset
data = pd.read_csv("student_scores.csv")

X = data[["Hours"]]
y = data["Marks"]

# Train model
model = LinearRegression()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        hours = float(request.form["hours"])
        predicted_marks = model.predict([[hours]])
        prediction = f"Predicted Marks: {predicted_marks[0]:.2f}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)