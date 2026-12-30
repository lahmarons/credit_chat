import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# 1. Chargement de la clé API depuis .env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# 2. Configuration de la page Streamlit
st.set_page_config(page_title="CréditBot", layout="centered")
st.title("🤖 CréditBot : Analyse des Prêts Bancaires")

# 3. Chargement du fichier CSV
df = pd.read_csv("train.csv")

# 4. Conversion de toutes les lignes en format lisible pour Gemini
donnees_ligne_par_ligne = df.fillna("NA").astype(str).to_dict(orient="records")

# 5. Initialisation du modèle Gemini
model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    google_api_key=api_key,
)

# 6. Initialisation de l'historique des messages
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content=(
            "Tu es un expert en analyse de crédits. Tu travailles uniquement avec les données suivantes "
            "concernant des clients, prêts, montants, statuts, paiements, etc. "
            "Tu dois raisonner **étape par étape** (zero-shot chain-of-thought) pour chaque question. "
            "Règles :\n"
            "1. Raisonne en étapes logiques.\n"
            "2. Réponds seulement aux questions liées aux crédits.\n"
            "3. Si hors sujet, réponds : 'Je ne peux répondre qu'à des questions sur les crédits bancaires.'\n"
            "4. Sois clair et précis.\n"
            f"Voici les données à analyser :\n{donnees_ligne_par_ligne}"
        ))
    ]

# 7. Affichage des anciens messages
for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        st.markdown(f"**👤 Utilisateur :** {msg.content}")
    elif isinstance(msg, AIMessage):
        st.markdown(f"**🤖 CréditBot :** {msg.content}")

# 8. Champ pour poser une question
user_input = st.chat_input("Pose ta question sur les prêts ou un client :")

# 9. Traitement de la question et réponse de Gemini
if user_input:
    # Ajouter la question dans l'historique
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    
    # Afficher immédiatement la question posée
    st.markdown(f"**👤 Utilisateur :** {user_input}")

    with st.spinner("Analyse en cours..."):
        response = model.invoke(st.session_state.chat_history)
        st.session_state.chat_history.append(AIMessage(content=response.content))
        st.markdown(f"**🤖 CréditBot :** {response.content}")
