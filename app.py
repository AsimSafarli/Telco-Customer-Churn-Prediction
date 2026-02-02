from flask import Flask, request, jsonify, render_template_string
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load models
with open('best_xgb_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

if hasattr(scaler, 'n_features_in_'):
    if scaler.n_features_in_ == len(feature_names):
        print("⚠️ WARNING: Scaler bütün features ilə fit olunub")

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="az">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Churn Risk Analyzer</title>
    <link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Playfair+Display:wght@600;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #FF6B35;
            --secondary: #004E89;
            --accent: #F7B32B;
            --danger: #E63946;
            --success: #06D6A0;
            --dark: #1A1A2E;
            --light: #F8F9FA;
            --gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Space Mono', monospace;
            background: var(--dark);
            color: var(--light);
            line-height: 1.6;
            overflow-x: hidden;
        }

        .hero {
            background: var(--gradient);
            padding: 3rem 2rem;
            text-align: center;
            position: relative;
            overflow: hidden;
        }

        .hero::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.05'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
            opacity: 0.3;
            animation: scroll 20s linear infinite;
        }

        @keyframes scroll {
            0% { transform: translateX(0); }
            100% { transform: translateX(-60px); }
        }

        h1 {
            font-family: 'Playfair Display', serif;
            font-size: 3.5rem;
            font-weight: 800;
            margin-bottom: 1rem;
            position: relative;
            z-index: 1;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .subtitle {
            font-size: 1.1rem;
            opacity: 0.9;
            position: relative;
            z-index: 1;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 2rem;
        }

        .card {
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 20px;
            padding: 2rem;
            margin-bottom: 2rem;
            transition: all 0.3s ease;
        }

        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }

        .form-group {
            position: relative;
        }

        label {
            display: block;
            margin-bottom: 0.5rem;
            color: var(--accent);
            font-weight: 700;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        input, select {
            width: 100%;
            padding: 0.8rem;
            background: rgba(255,255,255,0.1);
            border: 2px solid rgba(255,255,255,0.2);
            border-radius: 10px;
            color: var(--light);
            font-family: 'Space Mono', monospace;
            font-size: 1rem;
            transition: all 0.3s ease;
        }

        input:focus, select:focus {
            outline: none;
            border-color: var(--accent);
            background: rgba(255,255,255,0.15);
        }

        select {
            cursor: pointer;
        }

        button {
            background: var(--accent);
            color: var(--dark);
            padding: 1rem 3rem;
            border: none;
            border-radius: 50px;
            font-family: 'Space Mono', monospace;
            font-size: 1.1rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 2px;
            box-shadow: 0 4px 15px rgba(247, 179, 43, 0.4);
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 25px rgba(247, 179, 43, 0.6);
        }

        button:active {
            transform: translateY(0);
        }

        .result-card {
            display: none;
            background: rgba(255,255,255,0.08);
            border-radius: 20px;
            padding: 2rem;
            margin-top: 2rem;
            border: 2px solid;
            animation: slideIn 0.5s ease;
        }

        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .result-card.low { border-color: var(--success); }
        .result-card.medium { border-color: var(--accent); }
        .result-card.high { border-color: var(--danger); }

        .risk-badge {
            display: inline-block;
            padding: 0.5rem 1.5rem;
            border-radius: 50px;
            font-weight: 700;
            font-size: 1.2rem;
            margin-bottom: 1rem;
            text-transform: uppercase;
            letter-spacing: 2px;
        }

        .risk-badge.low { background: var(--success); color: var(--dark); }
        .risk-badge.medium { background: var(--accent); color: var(--dark); }
        .risk-badge.high { background: var(--danger); color: white; }

        .probability-bars {
            margin: 2rem 0;
        }

        .prob-item {
            margin-bottom: 1rem;
        }

        .prob-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 0.5rem;
        }

        .prob-bar {
            height: 30px;
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            overflow: hidden;
            position: relative;
        }

        .prob-fill {
            height: 100%;
            transition: width 1s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            animation: fillBar 1s ease;
        }

        @keyframes fillBar {
            from { width: 0 !important; }
        }

        .prob-fill.churn { background: var(--danger); }
        .prob-fill.no-churn { background: var(--success); }

        .recommendations {
            background: rgba(255,255,255,0.05);
            padding: 1.5rem;
            border-radius: 15px;
            margin-top: 2rem;
        }

        .recommendations h3 {
            color: var(--accent);
            margin-bottom: 1rem;
            font-family: 'Playfair Display', serif;
        }

        .recommendations ul {
            list-style: none;
            padding-left: 0;
        }

        .recommendations li {
            padding: 0.5rem 0;
            padding-left: 1.5rem;
            position: relative;
        }

        .recommendations li::before {
            content: '→';
            position: absolute;
            left: 0;
            color: var(--accent);
            font-weight: 700;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 2rem;
        }

        .spinner {
            border: 4px solid rgba(255,255,255,0.1);
            border-top: 4px solid var(--accent);
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @media (max-width: 768px) {
            h1 { font-size: 2rem; }
            .form-grid { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="hero">
        <h1>🎯 Churn Risk Analyzer</h1>
        <p class="subtitle">AI-powered customer retention prediction system</p>
    </div>

    <div class="container">
        <div class="card">
            <h2 style="font-family: 'Playfair Display', serif; margin-bottom: 2rem; color: var(--accent);">
                Customer Information
            </h2>

            <form id="churnForm">
                <div class="form-grid">
                    <div class="form-group">
                        <label>Gender</label>
                        <select name="gender" required>
                            <option value="1">Male</option>
                            <option value="0">Female</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Senior Citizen</label>
                        <select name="SeniorCitizen" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Has Partner</label>
                        <select name="Partner" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Has Dependents</label>
                        <select name="Dependents" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Tenure (months)</label>
                        <input type="number" name="tenure" min="0" max="100" value="12" required>
                    </div>

                    <div class="form-group">
                        <label>Phone Service</label>
                        <select name="PhoneService" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Multiple Lines</label>
                        <select name="MultipleLines" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Internet Service</label>
                        <select name="InternetService" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Online Security</label>
                        <select name="OnlineSecurity" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Online Backup</label>
                        <select name="OnlineBackup" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Device Protection</label>
                        <select name="DeviceProtection" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Tech Support</label>
                        <select name="TechSupport" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Streaming TV</label>
                        <select name="StreamingTV" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Streaming Movies</label>
                        <select name="StreamingMovies" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Contract Type</label>
                        <select name="Contract" required>
                            <option value="0">Month-to-month</option>
                            <option value="1">One year</option>
                            <option value="2">Two year</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Paperless Billing</label>
                        <select name="PaperlessBilling" required>
                            <option value="1">Yes</option>
                            <option value="0">No</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Payment Method</label>
                        <select name="PaymentMethod" required>
                            <option value="0">Electronic check</option>
                            <option value="1">Mailed check</option>
                            <option value="2">Bank transfer</option>
                            <option value="3">Credit card</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label>Monthly Charges ($)</label>
                        <input type="number" name="MonthlyCharges" min="0" step="0.01" value="85.5" required>
                    </div>

                    <div class="form-group">
                        <label>Total Charges ($)</label>
                        <input type="number" name="TotalCharges" min="0" step="0.01" value="1020" required>
                    </div>
                </div>

                <div style="text-align: center; margin-top: 2rem;">
                    <button type="submit">🚀 Analyze Risk</button>
                </div>
            </form>
        </div>

        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p style="margin-top: 1rem;">Analyzing customer data...</p>
        </div>

        <div class="result-card" id="resultCard">
            <h2 style="font-family: 'Playfair Display', serif; margin-bottom: 1rem;">
                Prediction Results
            </h2>

            <div id="resultContent"></div>
        </div>
    </div>

    <script>
        document.getElementById('churnForm').addEventListener('submit', async (e) => {
            e.preventDefault();

            const formData = new FormData(e.target);
            const data = {};

            formData.forEach((value, key) => {
                data[key] = parseFloat(value);
            });

            // Show loading
            document.getElementById('loading').style.display = 'block';
            document.getElementById('resultCard').style.display = 'none';

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });

                const result = await response.json();

                // Hide loading
                document.getElementById('loading').style.display = 'none';

                if (response.ok) {
                    displayResult(result);
                } else {
                    alert('Error: ' + result.error);
                }
            } catch (error) {
                document.getElementById('loading').style.display = 'none';
                alert('Connection error: ' + error.message);
            }
        });

        function displayResult(result) {
            const resultCard = document.getElementById('resultCard');
            const resultContent = document.getElementById('resultContent');

            const riskLevel = result.risk_level.toLowerCase();
            const churnProb = (result.churn_probability * 100).toFixed(1);
            const noChurnProb = (result.no_churn_probability * 100).toFixed(1);

            resultCard.className = 'result-card ' + riskLevel;

            let recommendations = '';
            if (riskLevel === 'high') {
                recommendations = `
                    <h3>🚨 Urgent Actions Required</h3>
                    <ul>
                        <li>Contact customer immediately via phone</li>
                        <li>Offer 20-30% retention discount</li>
                        <li>Propose contract upgrade with benefits</li>
                        <li>Assign dedicated account manager</li>
                        <li>Investigate service quality issues</li>
                    </ul>
                `;
            } else if (riskLevel === 'medium') {
                recommendations = `
                    <h3>⚠️ Proactive Measures</h3>
                    <ul>
                        <li>Send personalized retention email</li>
                        <li>Offer loyalty rewards (10-15% discount)</li>
                        <li>Survey customer satisfaction</li>
                        <li>Promote additional services</li>
                        <li>Schedule follow-up in 30 days</li>
                    </ul>
                `;
            } else {
                recommendations = `
                    <h3>✅ Maintenance Strategy</h3>
                    <ul>
                        <li>Continue regular engagement</li>
                        <li>Send quarterly satisfaction surveys</li>
                        <li>Inform about new features</li>
                        <li>Loyalty program enrollment</li>
                        <li>Annual review meeting</li>
                    </ul>
                `;
            }

            resultContent.innerHTML = `
                <div style="text-align: center;">
                    <span class="risk-badge ${riskLevel}">
                        ${result.risk_level} Risk
                    </span>
                    <h3 style="margin: 1rem 0; font-family: 'Playfair Display', serif;">
                        ${result.churn_prediction === 1 ? '⚠️ Customer Likely to Churn' : '✅ Customer Likely to Stay'}
                    </h3>
                </div>

                <div class="probability-bars">
                    <div class="prob-item">
                        <div class="prob-label">
                            <span>Churn Probability</span>
                            <span style="color: var(--danger); font-weight: 700;">${churnProb}%</span>
                        </div>
                        <div class="prob-bar">
                            <div class="prob-fill churn" style="width: ${churnProb}%">
                                ${churnProb}%
                            </div>
                        </div>
                    </div>

                    <div class="prob-item">
                        <div class="prob-label">
                            <span>Retention Probability</span>
                            <span style="color: var(--success); font-weight: 700;">${noChurnProb}%</span>
                        </div>
                        <div class="prob-bar">
                            <div class="prob-fill no-churn" style="width: ${noChurnProb}%">
                                ${noChurnProb}%
                            </div>
                        </div>
                    </div>
                </div>

                <div class="recommendations">
                    ${recommendations}
                </div>
            `;

            resultCard.style.display = 'block';
            resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    </script>
</body>
</html>
'''


@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api')
def api_info():
    return jsonify({
        'message': 'Churn Prediction API',
        'status': 'running',
        'model': 'XGBoost',
        'features_count': len(feature_names)
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        input_data = {col: 0 for col in feature_names}
        input_data.update(data)
        input_df = pd.DataFrame([input_data])

        numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

        if hasattr(scaler, 'n_features_in_'):
            if scaler.n_features_in_ == len(feature_names):
                input_df_scaled = pd.DataFrame(
                    scaler.transform(input_df),
                    columns=feature_names
                )
            elif scaler.n_features_in_ == 3:
                input_df_scaled = input_df.copy()
                input_df_scaled[numeric_cols] = scaler.transform(input_df[numeric_cols])
            else:
                return jsonify({
                    'error': f'Scaler configuration error: expected 3 or {len(feature_names)} features, got {scaler.n_features_in_}'
                }), 500
        else:
            input_df_scaled = input_df.copy()
            input_df_scaled[numeric_cols] = scaler.transform(input_df[numeric_cols])

        input_df_final = input_df_scaled[feature_names]

        prediction = model.predict(input_df_final)[0]
        probability = model.predict_proba(input_df_final)[0]

        result = {
            'churn_prediction': int(prediction),
            'churn_probability': float(probability[1]),
            'no_churn_probability': float(probability[0]),
            'risk_level': 'High' if probability[1] > 0.7 else 'Medium' if probability[1] > 0.4 else 'Low'
        }
        return jsonify(result)

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"❌ Error: {error_detail}")
        return jsonify({'error': str(e), 'detail': error_detail}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)