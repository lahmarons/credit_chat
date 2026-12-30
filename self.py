import streamlit as st
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
import pandas as pd
from collections import Counter

# 🔐 Charger la clé API
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# 🖼️ Configuration de la page
st.set_page_config(page_title="CrédiBot - Self-Consistency", layout="centered")
st.title("CrédiBot 🤖 (Self-Consistency CoT)")

# 📥 Charger CSV
try:
    df = pd.read_csv("train.csv")
    data_preview = df.fillna("NA").astype(str).to_dict(orient="records")[:5]
except Exception as e:
    st.error(f"Erreur lors du chargement du fichier CSV : {str(e)}")
    data_preview = []

# 🔁 Historique
if "history" not in st.session_state:
    st.session_state["history"] = []

# 📜 Affichage historique comme chat
for msg in st.session_state["history"]:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# 📥 Entrée utilisateur
if prompt := st.chat_input("Pose ta question sur une demande de crédit..."):
    user_msg = HumanMessage(content=prompt)
    st.session_state["history"].append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyse en cours (Self-Consistency)..."):
            model = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"), google_api_key=api_key)

            # Générer plusieurs raisonnements (ex: 5)
            raisonnements = []
            for i in range(5):
                temp_prompt = [
                    SystemMessage(content=f"""
Tu es un expert bancaire. 
Voici un aperçu des clients : {data_preview}
Pour chaque question, génère un raisonnement complet étape par étape
et une réponse finale à la question.
"""),
                    HumanMessage(content=f"Question: {prompt}\nRaisonnement alternatif {i+1}:")
                ]
                response = model.invoke(temp_prompt)
                raisonnements.append(response.content.strip())

            # Extraire la "réponse finale" de chaque raisonnement
            def extraire_finale(text):
                lines = [l.strip() for l in text.split("\n") if l.strip()]
                return lines[-1]  # simplification: dernière ligne comme réponse finale

            conclusions = [extraire_finale(r) for r in raisonnements]

            # Décider par vote majoritaire
            decision_finale = Counter(conclusions).most_common(1)[0][0]

            # Afficher tous les raisonnements et la décision finale
            resultat = f"### Raisonnements générés :\n\n" + "\n\n---\n\n".join(raisonnements)
            resultat += f"\n\n---\n\n**Réponse finale (majorité) :** {decision_finale}"

            st.markdown(resultat)
            st.session_state["history"].append(AIMessage(content=resultat))
