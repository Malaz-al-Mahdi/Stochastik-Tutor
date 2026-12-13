"""Paket C: chat UI. Start from the project folder with: streamlit run src/stochastik_tutor/app.py

TODO Paket C:
- Consent notice before logging in a user study.
- Short feedback buttons under each answer ("hilfreich" / "nicht hilfreich") for the evaluation.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit runs this file as a script

from stochastik_tutor.config import get_settings  # noqa: E402
from stochastik_tutor.logging_utils import log_exchange  # noqa: E402
from stochastik_tutor.pipeline import build_tutor  # noqa: E402
from stochastik_tutor.schemas import HintLevel, Message, TutorRequest  # noqa: E402

LEVEL_HELP = {
    HintLevel.FOLIE: "Ich zeige dir, auf welcher Folie das Thema steht.",
    HintLevel.DENKANSTOSS: "Ich gebe dir eine Frage oder einen Hinweis, wie du weiterkommst.",
    HintLevel.TEILSCHRITT: "Ich rechne einen Zwischenschritt mit dir vor.",
    HintLevel.AUSFUEHRLICH: "Ich erkläre den ganzen Weg. Den letzten Schritt machst du selbst.",
}
EXAMPLES = [
    "Wie wende ich den Satz von Bayes auf einen medizinischen Test an?",
    "Was ist der Unterschied zwischen unabhängig und disjunkt?",
    "Wie berechne ich den Erwartungswert einer Binomialverteilung?",
]
AVATARS = {"user": ":material/person:", "assistant": ":material/school:"}

st.set_page_config(page_title="Stochastik-Tutor", page_icon=":material/school:", layout="centered")
st.markdown(
    """
    <style>
      .block-container {max-width: 760px; padding-top: 2.5rem;}
      .tutor-sub {color: #5B6B7A; margin-top: -0.6rem; margin-bottom: 1.4rem;}
      .level-tag {display: inline-block; font-size: 0.78rem; color: #1F5F7A;
                  background: #E6F0F4; border-radius: 999px; padding: 0.1rem 0.6rem; margin-bottom: 0.3rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()


@st.cache_resource
def get_tutor():
    return build_tutor(settings)


if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]
    st.session_state.chat = []  # dicts: role, content, level, sources

# ---------- Sidebar ----------
with st.sidebar:
    st.subheader("Hilfestufe")
    level = st.select_slider(
        "Wie viel Hilfe möchtest du?",
        options=list(HintLevel),
        value=HintLevel.DENKANSTOSS,
        format_func=lambda lvl: f"{int(lvl)} · {lvl.label}",
        label_visibility="collapsed",
    )
    st.info(LEVEL_HELP[level], icon=":material/lightbulb:")
    st.caption("Fang ruhig mit wenig Hilfe an. Du kannst die Stufe jederzeit erhöhen.")

    st.divider()
    with st.expander("So funktioniert der Tutor"):
        st.markdown(
            "- Er sucht die passenden **Vorlesungsfolien** zu deiner Frage.\n"
            "- Er hilft dir beim Denken, nennt aber **nie das Endergebnis**.\n"
            "- Am Ende jeder Antwort stellt er dir eine kurze **Verständnisfrage**."
        )
    if st.button("Neues Gespräch", icon=":material/refresh:", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

    st.divider()
    judge = settings.judge_model if settings.use_judge else "aus"
    st.caption(f"Modell: {settings.tutor_model} · Prüfung: {judge}")

# ---------- Header ----------
st.title("Stochastik-Tutor")
st.markdown(
    '<p class="tutor-sub">Dein Lernbegleiter für Übungsaufgaben. Er hilft dir, selbst auf die Lösung zu kommen.</p>',
    unsafe_allow_html=True,
)


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Passende Folien ({len(sources)})", icon=":material/menu_book:"):
        for source in sources:
            st.markdown(f"**{source.chunk.citation}**")
            st.markdown(source.chunk.text)


# ---------- Chat history or welcome ----------
pending = st.session_state.pop("pending", None)

if not st.session_state.chat and not pending:
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        st.markdown(
            "Hallo! Schreib mir deine Frage oder die Aufgabe, an der du gerade sitzt. "
            "Links stellst du ein, wie viel Hilfe du möchtest."
        )
    st.markdown("**Beispiele zum Ausprobieren**")
    for i, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example-{i}", icon=":material/chat_bubble:", use_container_width=True):
            st.session_state.pending = example
            st.rerun()

for entry in st.session_state.chat:
    with st.chat_message(entry["role"], avatar=AVATARS[entry["role"]]):
        if entry["role"] == "assistant":
            st.markdown(f'<span class="level-tag">Stufe {int(entry["level"])} · {entry["level"].label}</span>',
                        unsafe_allow_html=True)
        st.markdown(entry["content"])
        if entry["role"] == "assistant":
            show_sources(entry["sources"])

# ---------- New question ----------
question = st.chat_input("Stell deine Frage zur Aufgabe ...") or pending
if question:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    history = [Message(e["role"], e["content"]) for e in st.session_state.chat]
    request = TutorRequest(question, level, history=history)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Ich schaue in die Folien ..."):
                response = get_tutor().respond(request)
        except RuntimeError as error:
            st.error("Der Tutor ist gerade nicht erreichbar. Bitte versuche es gleich noch einmal.",
                     icon=":material/cloud_off:")
            with st.expander("Technische Details"):
                st.code(str(error))
            st.stop()
        st.markdown(f'<span class="level-tag">Stufe {int(level)} · {level.label}</span>', unsafe_allow_html=True)
        st.markdown(response.text)
        show_sources(response.sources)

    st.session_state.chat += [
        {"role": "user", "content": question, "level": level, "sources": []},
        {"role": "assistant", "content": response.text, "level": level, "sources": response.sources},
    ]
    log_exchange(settings.log_dir, st.session_state.session_id, request, response)

st.caption("Der Tutor kann sich irren. Prüfe wichtige Schritte mit den Vorlesungsfolien.")
