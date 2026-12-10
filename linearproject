import math
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "linear.pkl"), "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default
FIELDS = [
    ("Square_Footage", "Square footage", 500, 5000, 10, 2000),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2022, 1, 2000),
    ("Lot_Size", "Lot size (acres)", 0.5, 5, 0.1, 2.5),
    ("Garage_Size", "Garage (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighborhood quality (1 to 10)", 1, 10, 1, 5),
]

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House price estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root{--navy:#0f2a4a;--blue:#1d5c8f;--sky:#bfe3f5;--amber:#ffb627;--coral:#ff6b5e;--white:#fff}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:Figtree,system-ui,sans-serif;color:var(--white);min-height:100vh;padding:32px 16px;
       background:linear-gradient(160deg,var(--navy),var(--blue))}
  main{max-width:1000px;margin:auto;display:grid;grid-template-columns:1fr 1fr;gap:40px;align-items:start}
  h1{font-family:'Bricolage Grotesque',sans-serif;font-size:clamp(2rem,5vw,3.2rem);line-height:1.05}
  .intro{color:var(--sky);margin:12px 0 20px}
  svg{width:100%;max-width:420px;display:block}
  .line{fill:none;stroke:var(--sky);stroke-width:3;stroke-linejoin:round;
        stroke-dasharray:1;stroke-dashoffset:1;animation:draw 1.8s ease forwards}
  .win{fill:var(--sky);opacity:.12;transition:fill .4s,opacity .4s,filter .4s}
  .lit .win{fill:var(--amber);opacity:1;filter:drop-shadow(0 0 9px var(--amber))}
  .lit .win:nth-of-type(2){transition-delay:.2s}
  .lit .win:nth-of-type(3){transition-delay:.4s}
  .price{font-family:'Bricolage Grotesque',sans-serif;font-size:clamp(2.4rem,7vw,4rem);
         color:var(--amber);margin-top:16px;font-variant-numeric:tabular-nums}
  .note{color:var(--sky);min-height:1.4em}
  form{background:var(--white);color:var(--navy);padding:28px;border-radius:20px;
       box-shadow:0 24px 60px rgba(5,18,36,.45);animation:rise .8s ease both}
  .field{margin-bottom:18px}
  label{display:flex;justify-content:space-between;gap:12px;font-weight:600;margin-bottom:6px}
  output{color:var(--blue)}
  input[type=range]{width:100%;accent-color:var(--coral);cursor:pointer}
  button{width:100%;padding:15px;border:0;border-radius:12px;background:var(--coral);color:var(--navy);
         font:600 1.1rem Figtree,sans-serif;cursor:pointer;transition:transform .2s,box-shadow .2s}
  button:hover{transform:translateY(-2px);box-shadow:0 10px 24px rgba(255,107,94,.45)}
  button:focus-visible,input:focus-visible{outline:3px solid var(--amber);outline-offset:3px}
  button:disabled{opacity:.6;cursor:wait}
  @keyframes draw{to{stroke-dashoffset:0}}
  @keyframes rise{from{opacity:0;transform:translateY(30px)}to{opacity:1;transform:none}}
  @media(max-width:760px){main{grid-template-columns:1fr;gap:24px}}
  @media(prefers-reduced-motion:reduce){*{animation-duration:.01s!important;transition:none!important}}
</style>
</head>
<body>
<main>
  <section>
    <h1>What is this house worth?</h1>
    <p class="intro">Set the details of the house and the model will estimate its price.</p>
    <svg id="house" viewBox="0 0 420 270" role="img" aria-label="House drawing">
      <path class="line" pathLength="1" d="M10 250H410M50 250V125H270V250M30 135L160 40L290 135M270 165H380V250M290 250V190H360V250M215 78V50H240V96M135 250V185H185V250"/>
      <rect class="win" x="75" y="150" width="40" height="40" rx="3"/>
      <rect class="win" x="205" y="150" width="40" height="40" rx="3"/>
      <rect class="win" x="140" y="92" width="40" height="34" rx="3"/>
    </svg>
    <div class="price" id="price" aria-live="polite">$ ---</div>
    <p class="note" id="note">Press the button to see the estimate.</p>
  </section>

  <form id="form">
    {% for name, label, lo, hi, step, value in fields %}
    <div class="field">
      <label for="{{ name }}">{{ label }} <output id="out_{{ name }}">{{ value }}</output></label>
      <input type="range" id="{{ name }}" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}" value="{{ value }}">
    </div>
    {% endfor %}
    <button id="btn" type="submit">Estimate price</button>
  </form>
</main>
<script>
const form = document.getElementById('form');
const house = document.getElementById('house');
const price = document.getElementById('price');
const note = document.getElementById('note');
const btn = document.getElementById('btn');
let frame;

form.addEventListener('input', e => {
  document.getElementById('out_' + e.target.name).textContent = e.target.value;
  house.classList.remove('lit');
  note.textContent = 'Details changed. Press the button to update.';
});

function countUp(target) {
  cancelAnimationFrame(frame);
  const start = performance.now();
  (function tick(now) {
    const t = Math.min(Math.max((now - start) / 1000, 0), 1);
    const value = target * (1 - Math.pow(1 - t, 3));
    price.textContent = '$ ' + Math.round(value).toLocaleString('en-US');
    if (t < 1) frame = requestAnimationFrame(tick);
  })(start);
}

form.addEventListener('submit', async e => {
  e.preventDefault();
  btn.disabled = true;
  note.textContent = 'Estimating...';
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(Object.fromEntries(new FormData(form)))
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    if (data.price <= 0) {
      price.textContent = '$ ---';
      note.textContent = 'The model cannot price this combination. Try other values.';
    } else {
      countUp(data.price);
      house.classList.add('lit');
      note.textContent = 'Estimated price';
    }
  } catch (err) {
    price.textContent = '$ ---';
    note.textContent = 'Could not get an estimate. Please try again.';
  } finally {
    btn.disabled = false;
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE, fields=FIELDS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    try:
        row = {}
        for name, label, lo, hi, _step, _default in FIELDS:
            value = float(data[name])
            if not math.isfinite(value) or not lo <= value <= hi:
                return jsonify(error=f"{label} must be between {lo} and {hi}"), 400
            row[name] = value
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please send a number for every field"), 400

    price = float(model.predict(pd.DataFrame([row]))[0])
    return jsonify(price=round(price, 2))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
