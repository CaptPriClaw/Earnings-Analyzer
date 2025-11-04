import streamlit as st
import processing  # This imports your new processing.py file
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Earnings Call Analyzer",
    page_icon="📈",
    layout="wide"
)

# --- Model Loading ---
try:
    # Now loading all three models
    asr_pipeline, sentiment_pipeline, ner_pipeline = processing.load_models()
except Exception as e:
    st.error("There was an error loading the models. Please check the terminal.")
    st.stop()

# --- Page Title ---
st.title("📈 Earnings Call Analyzer")
st.write(
    "Upload an earnings call audio file (MP3, WAV, M4A, etc.) to transcribe it, analyze sentiment, and extract key entities.")

# --- File Uploader ---
uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=["mp3", "wav", "m4a", "aac", "flac", "ogg"]
)

# --- Analysis Section ---
if uploaded_file is not None:
    st.audio(uploaded_file, format=uploaded_file.type)

    if st.button("Run Analysis", type="primary"):
        audio_bytes = uploaded_file.getvalue()

        # --- 1. Run Transcription ---
        st.header("1. Transcription")
        with st.spinner("Transcribing audio... This may take a few minutes for long files."):
            asr_result = processing.run_transcription(
                asr_pipeline,
                audio_bytes
            )

        transcribed_text = asr_result.get("text", "")

        if "[Error:" in transcribed_text:
            st.error(transcribed_text)
            st.stop()  # Stop if transcription fails
        elif "[No speech detected]" in transcribed_text:
            st.warning(transcribed_text)
            st.stop()  # Stop if no speech
        else:
            with st.expander("Show Full Transcription"):
                st.write(transcribed_text)

            # --- 2. Run Sentiment Analysis ---
            st.header("2. Sentiment Analysis")
            with st.spinner("Analyzing overall sentiment..."):
                sentiment_result = processing.run_sentiment_analysis(
                    sentiment_pipeline,
                    transcribed_text
                )

            label = sentiment_result.get('label', 'ERROR').upper()
            score = sentiment_result.get('score', 0.0)

            if label == 'POSITIVE':
                st.metric(label, f"{score:.2%} confidence", delta_color="normal")
            elif label == 'NEGATIVE':
                st.metric(label, f"{score:.2%} confidence", delta_color="inverse")
            else:
                st.metric(label, f"{score:.2%} confidence", delta_color="off")

            # --- 3. Run Key Entity Extraction (NER) ---
            st.header("3. Key Entity Extraction")
            with st.spinner("Extracting key entities..."):
                ner_results = processing.run_ner_extraction(
                    ner_pipeline,
                    transcribed_text
                )

            if "error" in ner_results:
                st.error(ner_results["error"])
            else:
                st.write("Found the following key entities mentioned in the call:")

                # ---
                # --- THIS IS THE FIX ---
                # ---
                # Display the new entities: ORG, PER, LOC
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("🏢 Organizations")
                    st.dataframe(pd.DataFrame(ner_results["ORG"], columns=["Organization"]))

                    st.subheader("📍 Locations")
                    st.dataframe(pd.DataFrame(ner_results["LOC"], columns=["Location"]))

                with col2:
                    st.subheader("👤 Persons")
                    st.dataframe(pd.DataFrame(ner_results["PER"], columns=["Person"]))
                # ---
                # --- END OF FIX ---
                # ---

else:
    st.info("Please upload an audio file to begin analysis.")