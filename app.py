"""
Démo : contrôle d'une transaction par IA, façon application mobile.
Lancer :  streamlit run app.py
Données et clients 100 % fictifs.
"""
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier

DATA = Path(__file__).parent / "donnees_clients.csv"
FEATURES = ["amount_eur", "distance_from_home_km", "is_foreign_tx", "is_new_device", "account_age_days",
            "customer_avg_amount_30d", "tx_count_24h", "minutes_since_last_tx", "hour", "day_of_week",
            "is_weekend", "is_night", "is_online", "amount_to_avg_ratio"]
REVIEW, BLOCK = 0.50, 0.90          # seuils de décision (suggestions à valider)
MODES = {"🏪 Paiement en magasin": ("chip_pin", 0, 4), "🛒 Achat en ligne": ("online", 0, 4),
         "🏧 Retrait d’espèces": ("atm", 0, 4), "✈️ Paiement à l’étranger": ("chip_pin", 1, 1100)}
SEGMENTS = {"standard": "Standard", "premium": "Premium", "student": "Étudiant"}
FIRST = ["Camille", "Lucas", "Emma", "Hugo", "Léa", "Nathan", "Chloé", "Louis", "Inès", "Jules",
         "Manon", "Adam", "Sarah", "Paul", "Zoé", "Noah", "Lina", "Tom", "Jade", "Eliott"]
LAST = ["Martin", "Bernard", "Dubois", "Thomas", "Robert", "Richard", "Petit", "Durand", "Leroy", "Moreau",
        "Simon", "Laurent", "Lefebvre", "Michel", "Garcia"]


def fake_name(cid):
    h = int(hashlib.md5(cid.encode()).hexdigest(), 16)
    return f"{FIRST[h % 20]} {LAST[(h // 20) % 15]}"


def add_features(df):
    df["hour"] = df["transaction_datetime"].dt.hour
    df["day_of_week"] = df["transaction_datetime"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = (df["hour"] < 5).astype(int)
    df["is_online"] = (df["payment_channel"] == "online").astype(int)
    df["amount_to_avg_ratio"] = df["amount_eur"] / df["customer_avg_amount_30d"]
    return df


@st.cache_resource
def load():
    df = add_features(pd.read_csv(DATA, parse_dates=["transaction_datetime"]))
    month = df["transaction_datetime"].dt.month
    train, test = df[month <= 4], df[month > 4]                     # entraînement jan.-avril, test mai-juin
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced",
                                           random_state=42).fit(train[FEATURES], train["is_fraud"])
    ai = model.predict_proba(test[FEATURES])[:, 1] >= REVIEW
    rules = test["fraud_rule_flag"] == 1
    y = test["is_fraud"] == 1
    perf = {name: (int((flag & y).sum()) / int(y.sum()), int((flag & y).sum()) / int(flag.sum()), int(flag.sum()))
            for name, flag in [("Règles classiques", rules), ("IA", pd.Series(ai, index=test.index))]}
    clients = df.groupby("customer_id").agg(
        segment=("customer_segment", "first"), age=("account_age_days", "max"), n=("amount_eur", "size"),
        avg=("customer_avg_amount_30d", "median"), minutes=("minutes_since_last_tx", "median"),
        count=("tx_count_24h", "median")).reset_index()
    clients["avg"] = clients["avg"].fillna(40.0)
    clients["label"] = [f"{fake_name(c)} (n°{c[3:]})" for c in clients["customer_id"]]
    return model, clients.set_index("label"), perf


def example(amount, mode, hour, new_device, far=False):
    st.session_state.update(amount=amount, mode=mode, hour=hour, newdev=new_device, burst=False, far=far)


def explain(amount, avg, foreign, night, new_device, burst, far):
    out = []
    if amount >= 3 * avg:
        out.append(f"Montant {amount / avg:.0f} fois supérieur aux habitudes du client")
    if amount >= 1000:
        out.append("Montant très élevé (1 000 € ou plus)")
    if foreign:
        out.append("Paiement à l’étranger")
    if night:
        out.append("Paiement de nuit (entre 0 h et 5 h)")
    if new_device:
        out.append("Appareil jamais utilisé par ce client")
    if burst:
        out.append("Plusieurs paiements en quelques minutes")
    if far and not foreign:
        out.append("Lieu inhabituel, loin du domicile")
    return out


st.set_page_config(page_title="Contrôle de transaction", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.block-container{max-width:940px;padding-top:2rem}
.stApp{background:#f3f5f9}
.card{background:#fff;border-radius:20px;padding:22px;box-shadow:0 2px 10px rgba(23,32,51,.08);margin-bottom:14px}
.res{border-radius:20px;padding:28px 22px;text-align:center;color:#fff;margin-bottom:14px}
.res h2{margin:0;font-size:30px;color:#fff}.res p{margin:8px 0 0;font-size:16px;opacity:.95}
.ok{background:#16803c}.rev{background:#d97706}.blk{background:#d92d20}
.sig li{margin:4px 0}.small{color:#5b6578;font-size:14px}
div.stButton>button{border-radius:12px;font-weight:600}
</style>""", unsafe_allow_html=True)

model, clients, perf = load()
st.session_state.setdefault("amount", 25.0)
st.session_state.setdefault("mode", list(MODES)[0])
st.session_state.setdefault("hour", 14)
st.session_state.setdefault("newdev", False)
st.session_state.setdefault("burst", False)
st.session_state.setdefault("far", False)

st.title("🛡️ Contrôle de transaction")
st.caption("Choisissez un client, saisissez un montant : l’IA décide en direct. Clients et données fictifs.")
left, right = st.columns(2, gap="large")

with left:
    st.markdown("#### 1. Le paiement")
    label = st.selectbox("Client", list(clients.index), key="client")
    c = clients.loc[label]
    st.caption(f"{SEGMENTS[c['segment']]} · compte de {c['age'] / 365:.0f} ans · dépense habituelle ≈ {c['avg']:.0f} € · {c['n']} paiements en base")
    amount = st.number_input("Montant (€)", min_value=0.01, max_value=10000.0, step=10.0, key="amount")
    mode = st.radio("Type de paiement", list(MODES), key="mode")
    with st.expander("Plus d’options"):
        hour = st.slider("Heure du paiement", 0, 23, key="hour")
        new_device = st.checkbox("Appareil jamais utilisé (achat en ligne)", key="newdev") if mode == "🛒 Achat en ligne" else False
        burst = st.checkbox("Plusieurs paiements en quelques minutes", key="burst")
        far = st.checkbox("Lieu inhabituel (loin du domicile)", key="far")
    st.markdown("<span class='small'>Exemples rapides :</span>", unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    b1.button("Achat courant", on_click=example, args=(25.0, "🏪 Paiement en magasin", 14, False), use_container_width=True)
    b2.button("À vérifier", on_click=example, args=(400.0, "🛒 Achat en ligne", 23, False, True), use_container_width=True)
    b3, b4 = st.columns(2)
    b3.button("Suspect", on_click=example, args=(1500.0, "🛒 Achat en ligne", 2, True, True), use_container_width=True)
    b4.button("Étranger", on_click=example, args=(900.0, "✈️ Paiement à l’étranger", 3, False), use_container_width=True)

channel, foreign, distance = MODES[mode]
if far and not foreign:
    distance = 250
row = pd.DataFrame([{
    "amount_eur": amount, "distance_from_home_km": distance, "is_foreign_tx": foreign, "is_new_device": int(new_device),
    "account_age_days": c["age"], "customer_avg_amount_30d": c["avg"],
    "tx_count_24h": 4 if burst else int(round(c["count"])), "minutes_since_last_tx": 3.0 if burst else c["minutes"],
    "hour": hour, "day_of_week": 3, "is_weekend": 0, "is_night": int(hour < 5), "is_online": int(channel == "online"),
    "amount_to_avg_ratio": amount / c["avg"]}])
score = float(model.predict_proba(row[FEATURES])[0, 1])
night = hour < 5
rules_hit = [name for name, hit in [("montant ≥ 1 000 €", amount >= 1000), ("étranger", bool(foreign)),
                                    ("rafale", burst), ("en ligne la nuit > 300 €", channel == "online" and night and amount > 300)] if hit]

with right:
    st.markdown("#### 2. Décision de l’IA")
    if score >= BLOCK:
        css, title, text = "blk", "⛔ Transaction bloquée", "Suspicion de fraude. Le client est prévenu immédiatement."
    elif score >= REVIEW:
        css, title, text = "rev", "⚠️ Vérification demandée", "Le client doit confirmer ce paiement dans son application."
    else:
        css, title, text = "ok", "✅ Transaction validée", "Aucun signal inquiétant."
    st.markdown(f"<div class='res {css}'><h2>{title}</h2><p>{text}</p></div>", unsafe_allow_html=True)
    st.markdown(f"**Risque de fraude estimé : {score:.0%}**")
    st.progress(min(score, 1.0))
    reasons = explain(amount, c["avg"], foreign, night, new_device, burst, far)
    st.markdown("<div class='card'><b>Signaux détectés</b><ul class='sig'>" +
                ("".join(f"<li>{r}</li>" for r in reasons) if reasons else "<li>Aucun signal particulier</li>") + "</ul></div>", unsafe_allow_html=True)
    st.markdown("<div class='card'><b>Comparaison</b><br>Règles classiques : " +
                ("🚨 alerte (" + ", ".join(rules_hit) + ")" if rules_hit else "aucune alerte") + "<br>IA : " +
                ("🚨 " + title.split(' ', 1)[1].lower() if score >= REVIEW else "aucune alerte") + "</div>", unsafe_allow_html=True)

with st.expander("Comment fonctionne l’IA ? Performances"):
    st.write("Le modèle apprend à reconnaître les paiements frauduleux sur janvier-avril, puis il est testé sur mai-juin, des mois qu’il n’a jamais vus. "
             "Voici sa performance sur ces deux mois (données synthétiques, donc plus favorables que la réalité) :")
    st.table(pd.DataFrame({m: {"Fraudes détectées": f"{r:.0%}", "Alertes justifiées": f"{p:.0%}", "Nombre d’alertes": a}
                           for m, (r, p, a) in perf.items()}).T)
