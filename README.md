# CrédiBot

Quatre prototypes de chat qui analysent des demandes de crédit avec un LLM, chacun avec une
stratégie de raisonnement différente. Le but est de comparer la qualité et la cohérence des réponses.

Projet réalisé pendant mon stage d'été 2025, avec Python, LangChain, Google Gemini et Streamlit.

| Fichier | Stratégie | Principe |
|---|---|---|
| `zero_shot.py` | Zero-shot Chain-of-Thought | Raisonnement étape par étape, sans exemple |
| `few_shot.py` | Few-shot Chain-of-Thought | Deux exemples de décisions fournis au modèle |
| `self.py` | Self-consistency | Cinq raisonnements générés, puis vote majoritaire |
| `react.py` | ReAct | Cycles réflexion, action et observation |

## Lancer un prototype

```bash
git clone https://github.com/lahmarons/credit_chat.git
cd credit_chat
pip install -r requirements.txt
cp .env.example .env        # puis y mettre sa clé Google
streamlit run zero_shot.py
```

La clé se crée gratuitement sur [Google AI Studio](https://aistudio.google.com/). Elle reste dans
`.env`, qui n'est pas versionné. Le modèle se change avec la variable `GEMINI_MODEL`.

## Données

`train.csv` contient les demandes de crédit données en contexte au modèle.

## Limites

- Les réponses viennent d'un LLM : elles illustrent une méthode de raisonnement et ne remplacent pas
  une vraie décision de crédit.
- Les données sont placées dans le prompt, ce qui limite la taille du fichier utilisable.
