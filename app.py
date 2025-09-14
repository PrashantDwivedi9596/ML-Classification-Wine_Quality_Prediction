from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np


# load the trained model
model_path = 'model.pkl'
with open(model_path, 'rb') as file:
  model = pickle.load(file)


app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        float_features = []
        for x in request.form.values():
            if x.strip() == "":
                return render_template("index.html", error="⚠ Please fill all fields before predicting!")
            float_features.append(float(x))

        # Convert to numpy array and reshape
        final_features = np.array(float_features).reshape(1, -1)

        # Make prediction
        prediction = model.predict(final_features)

        # Interpret result
        if prediction[0] == 1:
            pred_text = 'The wine is of GOOD quality 🍷✅'
        else:
            pred_text = 'The wine is of BAD quality 🍷❌'

        return render_template(
            "index.html",
            prediction_text=f"Predicted Quality: {prediction[0]}<br>{pred_text}"
        )

    except Exception as e:
        return render_template("index.html", error=f"⚠ Error: {str(e)}")




if __name__ == "__main__":
  app.run(debug=True)






