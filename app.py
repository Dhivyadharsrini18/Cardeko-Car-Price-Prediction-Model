"""
Flask Backend API for Car Price Prediction
Serves predictions from the trained ML model and hosts the frontend.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)

# ─── Load Model ──────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'car_price_model.pkl')

def load_model():
    """Load the trained model, scaler, and encoders from pickle."""
    if not os.path.exists(MODEL_PATH):
        print("[WARNING] Model file not found. Training a new model...")
        train_and_save_model()
    
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
    return data

def train_and_save_model():
    """Fallback: train a model if pickle doesn't exist."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.ensemble import GradientBoostingRegressor

    np.random.seed(42)
    n = 5000

    brands_models = {
        'Maruti': ['Swift', 'Alto', 'Baleno', 'WagonR', 'Dzire', 'Vitara Brezza', 'Ertiga', 'Ciaz'],
        'Hyundai': ['i20', 'Creta', 'Venue', 'Verna', 'i10', 'Tucson', 'Santro', 'Aura'],
        'Honda': ['City', 'Amaze', 'WR-V', 'Jazz', 'Civic', 'CR-V'],
        'Toyota': ['Innova', 'Fortuner', 'Glanza', 'Camry', 'Yaris', 'Etios'],
        'Tata': ['Nexon', 'Harrier', 'Tiago', 'Altroz', 'Safari', 'Punch'],
        'Mahindra': ['Scorpio', 'XUV500', 'Thar', 'Bolero', 'XUV300', 'Marazzo'],
        'Ford': ['EcoSport', 'Endeavour', 'Figo', 'Aspire', 'Freestyle'],
        'Renault': ['Kwid', 'Triber', 'Duster', 'Kiger', 'Captur'],
        'Volkswagen': ['Polo', 'Vento', 'Taigun', 'Tiguan', 'Ameo'],
        'BMW': ['3 Series', '5 Series', 'X1', 'X3', 'X5', '7 Series']
    }

    brand_price_range = {
        'Maruti': (3.5, 12), 'Hyundai': (4, 18), 'Honda': (6, 25),
        'Toyota': (7, 40), 'Tata': (5, 22), 'Mahindra': (6, 30),
        'Ford': (5, 35), 'Renault': (4, 15), 'Volkswagen': (6, 35),
        'BMW': (30, 80)
    }

    brand_names = list(brands_models.keys())
    brand_probs = [0.25, 0.20, 0.10, 0.08, 0.10, 0.08, 0.05, 0.05, 0.05, 0.04]

    data = []
    for _ in range(n):
        brand = np.random.choice(brand_names, p=brand_probs)
        model = np.random.choice(brands_models[brand])
        year = np.random.randint(2005, 2024)
        fuel_type = np.random.choice(['Petrol', 'Diesel', 'CNG'], p=[0.55, 0.35, 0.10])
        transmission = np.random.choice(['Manual', 'Automatic'], p=[0.65, 0.35])
        seller_type = np.random.choice(['Dealer', 'Individual'], p=[0.45, 0.55])
        owner = np.random.choice(['First Owner', 'Second Owner', 'Third Owner'], p=[0.55, 0.30, 0.15])

        low, high = brand_price_range[brand]
        present_price = round(np.random.uniform(low, high), 2)
        vehicle_age = 2024 - year
        kms_driven = int(max(500, np.random.normal(vehicle_age * 12000, vehicle_age * 3000 + 1000)))

        if brand == 'BMW':
            engine_cc = np.random.choice([1998, 2993, 2998, 2979, 4395])
            power_bhp = round(np.random.uniform(150, 340), 1)
        elif brand in ['Toyota', 'Mahindra', 'Ford']:
            engine_cc = np.random.choice([1197, 1462, 1498, 2393, 2694, 2755])
            power_bhp = round(np.random.uniform(70, 200), 1)
        else:
            engine_cc = np.random.choice([796, 998, 1197, 1248, 1497, 1498])
            power_bhp = round(np.random.uniform(40, 140), 1)

        seats = np.random.choice([5, 7, 8], p=[0.70, 0.20, 0.10])

        depreciation = 0.15
        base_selling = present_price * ((1 - depreciation) ** vehicle_age)
        if fuel_type == 'Diesel': base_selling *= 1.05
        elif fuel_type == 'CNG': base_selling *= 0.95
        if transmission == 'Automatic': base_selling *= 1.10
        if owner == 'Second Owner': base_selling *= 0.88
        elif owner == 'Third Owner': base_selling *= 0.75
        if seller_type == 'Dealer': base_selling *= 1.05
        if kms_driven > 100000: base_selling *= 0.92
        selling_price = max(0.3, round(base_selling + np.random.normal(0, 0.4), 2))

        data.append([brand, year, selling_price, present_price, kms_driven,
                     fuel_type, seller_type, transmission, owner, engine_cc, power_bhp, seats])

    columns = ['Brand', 'Year', 'Selling_Price', 'Present_Price', 'Kms_Driven',
               'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner', 'Engine_CC', 'Power_BHP', 'Seats']
    df = pd.DataFrame(data, columns=columns)

    df['Vehicle_Age'] = 2024 - df['Year']
    df.drop('Year', axis=1, inplace=True)

    label_encoders = {}
    for col in ['Brand', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    X = df.drop('Selling_Price', axis=1)
    y = df['Selling_Price']

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)

    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    y_pred = model.predict(X_test)

    model_data = {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_columns': list(X.columns),
        'model_name': 'Gradient Boosting Regressor',
        'r2_score': r2_score(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'brands': brand_names,
        'brand_models': brands_models,
    }

    os.makedirs('model', exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)

    print("[INFO] Model trained and saved successfully!")

# Load on startup
model_data = load_model()


# ─── Routes ──────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the frontend."""
    return send_from_directory('frontend', 'index.html')


@app.route('/api/info', methods=['GET'])
def model_info():
    """Return model metadata."""
    return jsonify({
        'model_name': model_data.get('model_name', 'Unknown'),
        'r2_score': round(float(model_data.get('r2_score', 0)), 4),
        'mae': round(float(model_data.get('mae', 0)), 4),
        'rmse': round(float(model_data.get('rmse', 0)), 4),
        'brands': model_data.get('brands', []),
        'brand_models': model_data.get('brand_models', {}),
        'features': model_data.get('feature_columns', []),
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict car price from input features."""
    try:
        data = request.json
        
        # Extract input values
        brand = data.get('brand', 'Maruti')
        fuel_type = data.get('fuel_type', 'Petrol')
        seller_type = data.get('seller_type', 'Individual')
        transmission = data.get('transmission', 'Manual')
        owner = data.get('owner', 'First Owner')
        present_price = float(data.get('present_price', 5))
        kms_driven = int(data.get('kms_driven', 30000))
        engine_cc = int(data.get('engine_cc', 1197))
        power_bhp = float(data.get('power_bhp', 82))
        seats = int(data.get('seats', 5))
        vehicle_age = int(data.get('vehicle_age', 3))

        # Encode categorical values
        encoders = model_data['label_encoders']
        encoded = {
            'Brand': encoders['Brand'].transform([brand])[0],
            'Fuel_Type': encoders['Fuel_Type'].transform([fuel_type])[0],
            'Seller_Type': encoders['Seller_Type'].transform([seller_type])[0],
            'Transmission': encoders['Transmission'].transform([transmission])[0],
            'Owner': encoders['Owner'].transform([owner])[0],
            'Present_Price': present_price,
            'Kms_Driven': kms_driven,
            'Engine_CC': engine_cc,
            'Power_BHP': power_bhp,
            'Seats': seats,
            'Vehicle_Age': vehicle_age,
        }

        # Create DataFrame with correct column order
        feature_cols = model_data['feature_columns']
        input_df = pd.DataFrame([encoded])[feature_cols]

        # Scale features
        input_scaled = model_data['scaler'].transform(input_df)

        # Predict
        predicted_price = model_data['model'].predict(input_scaled)[0]
        predicted_price = max(0.1, round(float(predicted_price), 2))

        return jsonify({
            'success': True,
            'predicted_price': predicted_price,
            'predicted_price_inr': f"{predicted_price * 100000:,.0f}",
            'model_used': model_data.get('model_name', 'Unknown'),
            'confidence': round(float(model_data.get('r2_score', 0)) * 100, 1),
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  Car Price Prediction - Flask Server")
    print("=" * 55)
    print(f"  Model: {model_data.get('model_name', 'N/A')}")
    print(f"  R2 Score: {model_data.get('r2_score', 0):.4f}")
    print(f"  Server: http://localhost:5000")
    print("=" * 55 + "\n")
    app.run(debug=True, port=5000)
