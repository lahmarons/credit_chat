import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv
import pandas as pd



# 🔐 Charger la clé API
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")



# 🖼️ Configuration de la page
st.set_page_config(page_title="CrédiBot ", layout="centered")
st.title("CrédiBot 🤖")


# 🎛️ Paramètres du modèle
st.sidebar.title("Paramètres du modèle")
temperature = st.sidebar.slider("Température", 0.0, 1.0, 0.7, 0.1)
max_tokens = st.sidebar.slider("Max tokens", 64, 2048, 512, 64)





# 🤖 Initialisation modèle (❗ modèle corrigé)
model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    google_api_key=api_key,
    temperature=temperature,
    max_output_tokens=max_tokens
)



# 📥 Chargement du fichier CSV train.csv
try:
    df = pd.read_csv("train.csv")
    # Convertir en liste de dict pour injecter dans le prompt
    data_records = df.fillna("NA").astype(str).to_dict(orient="records")
    # Limiter la taille (exemple 10 lignes) pour éviter un prompt trop gros
    data_preview = data_records[:10]
except Exception as e:
    st.error(f"Erreur lors du chargement du fichier CSV : {str(e)}")
    data_preview = []




# 🔁 Historique
if "history" not in st.session_state:
    st.session_state["history"] = []




# 📜 Affichage historique
for msg in st.session_state["history"]:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)



# 📥 Interaction utilisateur
if prompt := st.chat_input("Pose ta question sur une demande de crédit..."):
    user_msg = HumanMessage(content=prompt)
    st.session_state["history"].append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Réflexion et action en cours..."):
            try:
                # Construire le SystemMessage dynamique avec données CSV
                system_content = f"""
Tu es un agent bancaire intelligent qui utilise la stratégie ReAct (Reasoning + Acting).
Voici quelques données clients extraites d'un fichier CSV (extrait des 10 premiers clients) :
{data_preview}

À chaque étape, tu dois :
- Réfléchir : Think
- Agir : Act (poser une hypothèse ou faire un test mental)
- Observer le résultat : Observation
Continue ce cycle jusqu’à ce que tu puisses donner une Conclusion claire.

Réponds avec ce format :
Think: ...
Act: ...
Observation: ...
[répète autant que nécessaire]
Conclusion: ...
                """

                react_prompt = [
                    SystemMessage(content=system_content),
                    user_msg
                ]

                response = model.invoke(react_prompt).content
                st.markdown(response)
                st.session_state["history"].append(AIMessage(content=response))

            except Exception as e:
                st.error(f"❌ Erreur : {str(e)}")
