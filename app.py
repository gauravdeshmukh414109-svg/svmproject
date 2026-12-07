import os
import pickle
import warnings

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "svm.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = ["Age", "Gender", "Region", "Occupation", "Income"]

# ---------------------------------------------------------------------------
# Label encodings used while training the model.
# !! Change the TEXT labels below if they differ from your training data !!
# (the numbers on the left are what the model actually receives)
# ---------------------------------------------------------------------------
GENDER = {0: "Female", 1: "Male"}
REGION = {0: "Rural", 1: "Urban"}
OCCUPATION = {0: "Business", 1: "Government Job", 2: "Student", 3: "Private Job"}

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SVM Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  :root{
    --c1:#7c3aed; --c2:#06b6d4; --c3:#f472b6;
    --glass:rgba(255,255,255,.09); --border:rgba(255,255,255,.22);
  }
  body{
    font-family:'Poppins',system-ui,sans-serif; min-height:100vh;
    display:flex; align-items:center; justify-content:center; padding:24px;
    color:#fff; overflow-x:hidden;
    background:linear-gradient(-45deg,#0f0c29,#302b63,#24243e,#1a1040);
    background-size:400% 400%; animation:bg 16s ease infinite;
  }
  @keyframes bg{0%{background-position:0 50%}50%{background-position:100% 50%}100%{background-position:0 50%}}

  /* floating blobs */
  .blob{position:fixed;border-radius:50%;filter:blur(70px);opacity:.55;z-index:0;animation:float 12s ease-in-out infinite}
  .b1{width:340px;height:340px;background:var(--c1);top:-80px;left:-80px}
  .b2{width:300px;height:300px;background:var(--c2);bottom:-90px;right:-60px;animation-delay:-4s}
  .b3{width:220px;height:220px;background:var(--c3);top:45%;left:60%;animation-delay:-8s}
  @keyframes float{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(40px,-50px) scale(1.15)}}

  .card{
    position:relative; z-index:1; width:100%; max-width:520px; padding:38px 34px;
    background:var(--glass); border:1px solid var(--border); border-radius:26px;
    backdrop-filter:blur(22px); -webkit-backdrop-filter:blur(22px);
    box-shadow:0 25px 60px rgba(0,0,0,.45); animation:rise .9s cubic-bezier(.2,.8,.2,1) both;
  }
  @keyframes rise{from{opacity:0;transform:translateY(40px) scale(.96)}to{opacity:1;transform:none}}

  .icon{
    width:70px;height:70px;margin:0 auto 14px;border-radius:20px;display:grid;place-items:center;
    font-size:34px;background:linear-gradient(135deg,var(--c1),var(--c2));
    box-shadow:0 10px 30px rgba(124,58,237,.6); animation:pulse 2.8s ease-in-out infinite;
  }
  @keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.08)}}
  h1{text-align:center;font-size:1.75rem;font-weight:700;
     background:linear-gradient(90deg,#fff,#a5f3fc,#f9a8d4);-webkit-background-clip:text;background-clip:text;color:transparent}
  .sub{text-align:center;font-size:.88rem;font-weight:300;opacity:.8;margin:6px 0 26px}

  .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  .field{display:flex;flex-direction:column;gap:6px}
  .field.full{grid-column:1/-1}
  label{font-size:.78rem;font-weight:500;letter-spacing:.4px;opacity:.9}
  input,select{
    width:100%;padding:13px 14px;border-radius:13px;font:inherit;font-size:.95rem;color:#fff;
    background:rgba(255,255,255,.08);border:1px solid var(--border);outline:none;transition:.3s;
  }
  select option{color:#111}
  input::placeholder{color:rgba(255,255,255,.45)}
  input:focus,select:focus{border-color:var(--c2);background:rgba(255,255,255,.14);
     box-shadow:0 0 0 4px rgba(6,182,212,.25);transform:translateY(-2px)}

  button{
    position:relative;overflow:hidden;margin-top:24px;width:100%;padding:15px;border:0;border-radius:14px;
    font:inherit;font-weight:600;font-size:1rem;color:#fff;cursor:pointer;
    background:linear-gradient(90deg,var(--c1),var(--c2),var(--c3));background-size:200% 100%;
    transition:.4s;box-shadow:0 10px 28px rgba(124,58,237,.5);
  }
  button:hover{background-position:100% 0;transform:translateY(-3px);box-shadow:0 16px 34px rgba(6,182,212,.5)}
  button:active{transform:scale(.97)}
  button::after{content:"";position:absolute;top:0;left:-120%;width:60%;height:100%;
     background:linear-gradient(120deg,transparent,rgba(255,255,255,.45),transparent);transform:skewX(-20deg)}
  button:hover::after{left:140%;transition:.8s}
  button.loading{pointer-events:none;opacity:.8}

  .result{margin-top:24px;padding:22px;border-radius:18px;text-align:center;display:none;border:1px solid var(--border)}
  .result.show{display:block;animation:pop .6s cubic-bezier(.2,1.4,.4,1) both}
  .result.yes{background:linear-gradient(135deg,rgba(16,185,129,.35),rgba(6,182,212,.25))}
  .result.no{background:linear-gradient(135deg,rgba(244,63,94,.35),rgba(249,115,22,.25))}
  .result.err{background:rgba(239,68,68,.3)}
  @keyframes pop{from{opacity:0;transform:scale(.7) rotate(-3deg)}to{opacity:1;transform:none}}
  .emoji{font-size:48px;display:block;animation:bounce 1s ease .3s both}
  @keyframes bounce{0%,100%{transform:translateY(0)}40%{transform:translateY(-14px)}70%{transform:translateY(-5px)}}
  .label{font-size:.8rem;opacity:.8;margin-top:6px;text-transform:uppercase;letter-spacing:2px}
  .value{font-size:2rem;font-weight:700;margin-top:2px}
  footer{margin-top:20px;text-align:center;font-size:.72rem;opacity:.55}

  @media(max-width:480px){.grid{grid-template-columns:1fr}.card{padding:30px 22px}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>

<main class="card">
  <div class="icon">🤖</div>
  <h1>SVM Predictor</h1>
  <p class="sub">Enter the details below to get an instant prediction</p>

  <form id="form" autocomplete="off">
    <div class="grid">
      <div class="field">
        <label for="age">Age</label>
        <input type="number" id="age" min="1" max="120" placeholder="e.g. 28" required>
      </div>
      <div class="field">
        <label for="gender">Gender</label>
        <select id="gender" required>
          {% for k, v in gender.items() %}<option value="{{k}}">{{v}}</option>{% endfor %}
        </select>
      </div>
      <div class="field">
        <label for="region">Region</label>
        <select id="region" required>
          {% for k, v in region.items() %}<option value="{{k}}">{{v}}</option>{% endfor %}
        </select>
      </div>
      <div class="field">
        <label for="occupation">Occupation</label>
        <select id="occupation" required>
          {% for k, v in occupation.items() %}<option value="{{k}}">{{v}}</option>{% endfor %}
        </select>
      </div>
      <div class="field full">
        <label for="income">Income (₹)</label>
        <input type="number" id="income" min="0" step="500" placeholder="e.g. 25000" required>
      </div>
    </div>
    <button type="submit" id="btn">✨ Predict Now</button>
  </form>

  <div id="result" class="result">
    <span class="emoji" id="emoji"></span>
    <div class="label">Prediction</div>
    <div class="value" id="value"></div>
  </div>
  <footer>Powered by Flask &amp; scikit-learn SVM</footer>
</main>

<script>
const form = document.getElementById('form');
const btn = document.getElementById('btn');
const box = document.getElementById('result');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  btn.classList.add('loading'); btn.textContent = '⏳ Predicting...';
  box.className = 'result';
  const payload = {
    Age: +document.getElementById('age').value,
    Gender: +document.getElementById('gender').value,
    Region: +document.getElementById('region').value,
    Occupation: +document.getElementById('occupation').value,
    Income: +document.getElementById('income').value
  };
  try {
    const res = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Something went wrong');
    const yes = String(data.prediction).toLowerCase() === 'yes';
    box.className = 'result show ' + (yes ? 'yes' : 'no');
    document.getElementById('emoji').textContent = yes ? '🎉' : '😕';
    document.getElementById('value').textContent = String(data.prediction).toUpperCase();
  } catch (err) {
    box.className = 'result show err';
    document.getElementById('emoji').textContent = '⚠️';
    document.getElementById('value').textContent = 'Error';
    document.querySelector('#result .label').textContent = err.message;
  } finally {
    btn.classList.remove('loading'); btn.textContent = '✨ Predict Now';
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(
        PAGE, gender=GENDER, region=REGION, occupation=OCCUPATION
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        row = pd.DataFrame([[float(data[c]) for c in FEATURES]], columns=FEATURES)
        pred = model.predict(row)[0]
        return jsonify({"prediction": str(pred)})
    except KeyError as e:
        return jsonify({"error": f"Missing field: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
