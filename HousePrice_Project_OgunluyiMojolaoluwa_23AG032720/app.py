from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model
# We use os.path to ensure it works on both Windows and Linux (Deployment)
model_path = os.path.join(os.path.dirname(__file__), 'model', 'house_price_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get data from form and convert to float
            overall_qual = float(request.form['overall_qual'])
            gr_liv_area = float(request.form['gr_liv_area'])
            total_bsmt_sf = float(request.form['total_bsmt_sf'])
            garage_cars = float(request.form['garage_cars'])
            full_bath = float(request.form['full_bath'])
            year_built = float(request.form['year_built'])

            # Create input array (Must match the order of training features)
            # Features: ['OverallQual', 'GrLivArea', 'TotalBsmtSF', 'GarageCars', 'FullBath', 'YearBuilt']
            features = np.array([[overall_qual, gr_liv_area, total_bsmt_sf, garage_cars, full_bath, year_built]])

            # Predict
            prediction = model.predict(features)
            output = round(prediction[0], 2)

            return render_template('index.html', prediction_text=f'Estimated House Price: ${output:,.2f}')
        
        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)