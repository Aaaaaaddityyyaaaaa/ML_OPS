from flask import render_template , Flask ,request , jsonify 
import joblib
import numpy as np

app = Flask(__name__)
model= joblib.load("model.joblib")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict" , methods = ["POST"])
def predict() :
  sep_len = float(request.form["sep_len"])
  sep_wid = float(request.form["sep_wid"])
  pet_len = float(request.form["pet_len"])
  pet_wid = float(request.form["pet_wid"])
  features = np.array([[sep_len, sep_wid, pet_len, pet_wid]])
  prediction = model.predict(features)[0]

  return render_template("index.html", prediction=prediction)
  
if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000,debug=True)