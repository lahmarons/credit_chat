import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# ==========================
# 1. Chargement de la clé API
# ==========================
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# ==========================
# 2. Config Streamlit
# ==========================
st.set_page_config(page_title="CréditBot - Few-Shot CoT", layout="centered")
st.title("🤖 CréditBot : Analyse des Prêts Bancaires (Few-Shot Chain-of-Thought)")

# ==========================
# 3. Lecture du CSV
# ==========================
try:
    df = pd.read_csv("train.csv")
except FileNotFoundError:
    st.error("❌ Le fichier train.csv est introuvable dans le dossier du script.")
    st.stop()

df_clean = df.fillna("NA").astype(str)
echantillon = df_clean.head(5).to_dict(orient="records")

# ==========================
# 4. Initialisation du modèle
# ==========================
model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    google_api_key=api_key,
)

# ==========================
# 5. Contexte initial + mémoire
# ==========================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content=(
            "Tu es un expert en analyse de crédits. Tu dois raisonner **étape par étape** "
            "(Few-Shot Chain-of-Thought) pour évaluer si un client peut obtenir un prêt. "
            "Tu dois également **te souvenir des informations précédemment données** "
            "et t'en servir pour répondre aux questions suivantes même si elles sont incomplètes.\n\n"
            "Exemple 1 :\n"
            "Q : Client avec revenu annuel 50 000 $, score de crédit 750, prêt demandé 10 000 $ sur 3 ans ?\n"
            "Raisonnement : 1) Score > 700 = faible risque. 2) Revenu stable > 40 000 $ = bonne capacité. "
            "3) Montant raisonnable par rapport au revenu.\n"
            "Réponse : Oui, prêt probable.\n\n"
            "Exemple 2 :\n"
            "Q : Client avec revenu 20 000 $, score 580, prêt demandé 15 000 $ sur 5 ans ?\n"
            "Raisonnement : 1) Score < 600 = risque élevé. 2) Revenu faible pour montant élevé. "
            "3) Durée longue = plus de risque.\n"
            "Réponse : Non, prêt non recommandé.\n\n"
            "Règles :\n"
            "1. Raisonne logiquement en étapes.\n"
            "2. Réponds uniquement aux questions liées aux crédits.\n"
            "3. Si hors sujet, réponds : 'Je ne peux répondre qu'à des questions sur les crédits bancaires.'\n"
            "4. Sois clair et précis.\n"
            "5. Utilise les infos passées pour compléter les questions incomplètes."
            f"\n\nVoici un extrait des données :\n{echantillon}"
        ))
    ]

# ==========================
# 6. Affichage de l'historique
# ==========================
for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        st.markdown(f"**👤 Utilisateur :** {msg.content}")
    elif isinstance(msg, AIMessage):
        st.markdown(f"**🤖 CréditBot :** {msg.content}")

# ==========================
# 7. Entrée utilisateur
# ==========================
user_input = st.chat_input("Pose ta question sur les prêts :")

if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.spinner("Analyse en cours..."):
        response = model.invoke(st.session_state.chat_history)
    st.session_state.chat_history.append(AIMessage(content=response.content))
    st.rerun()  # 🔹 Recharge la page pour afficher l'historique complet
