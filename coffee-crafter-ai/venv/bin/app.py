import io
import os
import tempfile

import streamlit as st
from google import genai
from google.genai import types
from PIL import Image


st.set_page_config(page_title="Coffee Crafter AI", page_icon="☕", layout="wide")


api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY"))

if not api_key:
    st.error("Please add your Gemini API Key to Streamlit secrets or environment variables.")
    st.stop()

client = genai.Client(api_key=api_key)

SYSTEM_INSTRUCTION = """
You are Coffee Crafter AI, an expert barista coach.
Continue the conversation naturally, remember prior turns, and use the user's brew setup to personalize every answer.
Analyze coffee images and videos when attached, especially grind size, roast color, crema, pour height, saturation, and flow rate.
Keep answers practical and concise. Prefer grams, ratios, temperatures, and brew times over vague advice.
If you are unsure, say what extra detail or camera angle would help.
"""

BREW_METHODS = [
    "V60",
    "Chemex",
    "French Press",
    "AeroPress",
    "Espresso",
    "Cold Brew",
    "Drip Machine",
]

GRIND_SIZES = [
    "Extra Fine",
    "Fine",
    "Medium-Fine",
    "Medium",
    "Medium-Coarse",
    "Coarse",
    "Extra Coarse",
]

DEFAULT_STATE = {
    "brew_method": "V60",
    "coffee_dose": 20,
    "target_output": 320,
    "water_temp": 202,
    "brew_time": 180,
    "grind_size": "Medium",
}


def initialize_session_state():
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "messages" not in st.session_state:
        st.session_state.messages = []


def format_seconds(total_seconds):
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}:{seconds:02d}"


def detect_attachment_kind(file_name, mime_type=""):
    lower_name = file_name.lower()

    if mime_type.startswith("image/") or lower_name.endswith((".png", ".jpg", ".jpeg")):
        return "image"

    if mime_type.startswith("video/") or lower_name.endswith((".mp4", ".mov")):
        return "video"

    return "file"


def parse_chat_value(chat_value):
    if isinstance(chat_value, str):
        return chat_value.strip(), []

    return chat_value.text.strip(), list(chat_value.files)


def build_brew_setup():
    temperature_c = round((st.session_state.water_temp - 32) * 5 / 9, 1)
    ratio = st.session_state.target_output / max(st.session_state.coffee_dose, 1)

    return {
        "brew_method": st.session_state.brew_method,
        "coffee_dose": st.session_state.coffee_dose,
        "target_output": st.session_state.target_output,
        "water_temp": st.session_state.water_temp,
        "water_temp_c": temperature_c,
        "brew_time": st.session_state.brew_time,
        "grind_size": st.session_state.grind_size,
        "ratio": ratio,
    }


def brew_summary(brew_setup):
    output_label = "yield" if brew_setup["brew_method"] == "Espresso" else "water"

    return (
        f"{brew_setup['brew_method']} • "
        f"{brew_setup['coffee_dose']} g coffee • "
        f"{brew_setup['target_output']} g {output_label} • "
        f"1:{brew_setup['ratio']:.1f} • "
        f"{brew_setup['water_temp']} F ({brew_setup['water_temp_c']} C) • "
        f"{format_seconds(brew_setup['brew_time'])} • "
        f"{brew_setup['grind_size']} grind"
    )


def build_attachment_metadata(uploaded_files):
    metadata = []

    for uploaded_file in uploaded_files:
        metadata.append(
            {
                "name": uploaded_file.name,
                "kind": detect_attachment_kind(
                    uploaded_file.name, getattr(uploaded_file, "type", "")
                ),
            }
        )

    return metadata


def render_live_uploads(uploaded_files):
    for uploaded_file in uploaded_files:
        kind = detect_attachment_kind(
            uploaded_file.name, getattr(uploaded_file, "type", "")
        )

        if kind == "image":
            st.image(uploaded_file.getvalue(), caption=uploaded_file.name, use_container_width=True)
        elif kind == "video":
            st.video(uploaded_file.getvalue())
        else:
            st.caption(f"Attachment shared: {uploaded_file.name}")


def render_saved_attachments(attachments):
    for attachment in attachments:
        kind_label = attachment["kind"].capitalize()
        st.caption(f"{kind_label} shared: {attachment['name']}")


def render_message(message, live_uploads=None):
    with st.chat_message(message["role"]):
        if message.get("text"):
            st.markdown(message["text"])

        if message["role"] == "user" and message.get("brew_summary"):
            st.caption(message["brew_summary"])

        if live_uploads:
            render_live_uploads(live_uploads)
        else:
            render_saved_attachments(message.get("attachments", []))


def build_history_text(messages, limit=6):
    if not messages:
        return "No prior conversation yet."

    history_lines = []

    for message in messages[-limit:]:
        speaker = "User" if message["role"] == "user" else "Coffee Crafter AI"
        details = []

        if message.get("text"):
            details.append(message["text"])

        if message["role"] == "user" and message.get("brew_summary"):
            details.append(f"Brew setup: {message['brew_summary']}")

        if message.get("attachments"):
            attachment_text = ", ".join(
                f"{item['kind']} ({item['name']})" for item in message["attachments"]
            )
            details.append(f"Attachments: {attachment_text}")

        history_lines.append(f"{speaker}: {' | '.join(details) if details else '[no text]'}")

    return "\n".join(history_lines)


def generate_barista_response(user_text, uploaded_files, brew_setup, previous_messages):
    output_label = "Target yield" if brew_setup["brew_method"] == "Espresso" else "Water amount"
    attachment_metadata = build_attachment_metadata(uploaded_files)
    attachment_summary = ", ".join(
        f"{item['kind']}: {item['name']}" for item in attachment_metadata
    ) or "No new attachment"

    prompt = f"""
Conversation so far:
{build_history_text(previous_messages)}

Current brew setup:
- Method: {brew_setup['brew_method']}
- Coffee dose: {brew_setup['coffee_dose']} g
- {output_label}: {brew_setup['target_output']} g
- Ratio: 1:{brew_setup['ratio']:.1f}
- Water temperature: {brew_setup['water_temp']} F ({brew_setup['water_temp_c']} C)
- Target brew time: {format_seconds(brew_setup['brew_time'])}
- Grind size: {brew_setup['grind_size']}

Latest user request:
{user_text or 'The user shared an image or video for analysis and wants coaching.'}

New attachment:
- {attachment_summary}

Response instructions:
- Start with a quick diagnosis.
- Give 2 to 4 concrete adjustments.
- Mention grams, ratio, time, grind, and temperature when useful.
- If the attachment is unclear, ask one crisp follow-up question.
"""

    contents = []
    temp_paths = []

    try:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            kind = detect_attachment_kind(
                uploaded_file.name, getattr(uploaded_file, "type", "")
            )

            if kind == "image":
                image_buffer = io.BytesIO(file_bytes)
                image = Image.open(image_buffer)
                contents.append(image.copy())
                image.close()
            elif kind == "video":
                suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"

                # Gemini expects a file upload for video analysis.
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
                    temp_video.write(file_bytes)
                    temp_paths.append(temp_video.name)

                contents.append(client.files.upload(file=temp_paths[-1]))

        contents.append(prompt)

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.4,
            ),
        )

        return response.text or "I analyzed it, but I did not get any text back from the model."
    finally:
        for temp_path in temp_paths:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


initialize_session_state()

st.title("☕ Coffee Crafter AI")
st.markdown(
    "*Chat with your AI barista, dial in your brew settings, and attach a photo or video for analysis.*"
)

with st.sidebar:
    st.header("Brew Setup")
    st.selectbox("Brew method", BREW_METHODS, key="brew_method")
    st.slider("Coffee dose (g)", min_value=8, max_value=40, key="coffee_dose")

    output_label = (
        "Target yield (g)" if st.session_state.brew_method == "Espresso" else "Water amount (g/ml)"
    )
    st.slider(output_label, min_value=20, max_value=700, step=5, key="target_output")
    st.slider("Water temperature (F)", min_value=175, max_value=212, key="water_temp")
    st.slider("Target brew time (sec)", min_value=20, max_value=480, step=5, key="brew_time")
    st.select_slider("Grind size", options=GRIND_SIZES, key="grind_size")

    current_brew_setup = build_brew_setup()
    ratio_label = "Yield ratio" if current_brew_setup["brew_method"] == "Espresso" else "Brew ratio"
    st.metric(ratio_label, f"1:{current_brew_setup['ratio']:.1f}")
    st.caption(
        f"{current_brew_setup['water_temp']} F is about {current_brew_setup['water_temp_c']} C. "
        f"Target time: {format_seconds(current_brew_setup['brew_time'])}."
    )

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Tell me what you're brewing, attach a photo or video if you want, "
            "and I will help you dial in the next cup."
        )

for saved_message in st.session_state.messages:
    render_message(saved_message)

chat_value = st.chat_input(
    "Ask about your brew, grind, or extraction...",
    accept_file=True,
    file_type=["jpg", "jpeg", "png", "mp4", "mov"],
)

if chat_value is not None:
    user_text, uploaded_files = parse_chat_value(chat_value)

    if not user_text and not uploaded_files:
        st.warning("Please type a question or attach a photo/video.")
    else:
        brew_setup = build_brew_setup()
        previous_messages = list(st.session_state.messages)
        attachment_metadata = build_attachment_metadata(uploaded_files)
        message_text = user_text or "Can you analyze this upload and tell me what to change?"

        user_message = {
            "role": "user",
            "text": message_text,
            "brew_summary": brew_summary(brew_setup),
            "attachments": attachment_metadata,
        }

        st.session_state.messages.append(user_message)
        render_message(user_message, live_uploads=uploaded_files)

        with st.chat_message("assistant"):
            with st.spinner("Dialing in your brew..."):
                try:
                    assistant_text = generate_barista_response(
                        user_text=user_text,
                        uploaded_files=uploaded_files,
                        brew_setup=brew_setup,
                        previous_messages=previous_messages,
                    )
                    st.markdown(assistant_text)
                except Exception as error:
                    assistant_text = (
                        "I ran into an issue while analyzing that. "
                        "Please try again with a smaller file or send your question without the upload first."
                    )
                    st.error(f"An error occurred: {error}")
                    st.markdown(assistant_text)

        st.session_state.messages.append({"role": "assistant", "text": assistant_text})
