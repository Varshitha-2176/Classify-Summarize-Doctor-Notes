"""
Streamlit Web Interface for Doctor Notes Classification and Summarization
"""

import streamlit as st
import pandas as pd
import os
import sys
import torch

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Page config
st.set_page_config(
    page_title="Doctor Notes NLP",
    page_icon="🏥",
    layout="wide"
)

# Title
st.title("🏥 Doctor Notes Classification & Summarization")
st.markdown("### AutoML NLP Model for Medical Text Processing")

# Sidebar for model selection
st.sidebar.header("Model Selection")
task_type = st.sidebar.radio(
    "Choose Task Type:",
    [
        "Text Classification",
        "Text Summarization",
        "Batch CSV Processing (Classification)",
        "Batch CSV Processing (Summarization)",
        "Disease Information & Patient Tracker"
    ]
)

# Initialize session state
if 'classifier_loaded' not in st.session_state:
    st.session_state.classifier_loaded = False
if 'summarizer_loaded' not in st.session_state:
    st.session_state.summarizer_loaded = False

# Load models
@st.cache_resource
def load_classifier(model_path='./models/classifier'):
    """Load classifier model."""
    try:
        from train_classifier import DoctorNotesClassifier
        classifier = DoctorNotesClassifier()
        classifier.load_model(model_path)
        return classifier, None
    except Exception as e:
        return None, str(e)

@st.cache_resource
def load_summarizer(model_path='./models/summarizer'):
    """Load summarizer model."""
    try:
        from train_summarizer import DoctorNotesSummarizer
        summarizer = DoctorNotesSummarizer()
        summarizer.load_model(model_path)
        return summarizer, None
    except Exception as e:
        return None, str(e)

# Check if models exist
classifier_exists = os.path.exists('./models/classifier') and os.path.exists('./models/classifier/config.json')
summarizer_exists = os.path.exists('./models/summarizer') and os.path.exists('./models/summarizer/config.json')

# Main content area
if task_type == "Text Classification":
    st.header("📋 Text Classification")
    st.markdown("Classify **ANY doctor note** into categories: **Diagnosis**, **Medication**, **Test Results**, or **Follow-up Instructions**")
    st.info("💡 **Tip:** You can enter any medical note - the system will automatically classify it!")
    
    # Show model status
    if not classifier_exists:
        st.warning("⚠️ Trained classifier model not found!")
        st.info("""
        **To train the classifier:**
        1. Run `python prepare_data.py` to generate the dataset
        2. Run `python train_classifier.py` to train the model
        3. Refresh this page after training completes
        """)
        st.stop()
    
    # Load classifier
    if not st.session_state.classifier_loaded:
        with st.spinner("Loading classification model... This may take a moment."):
            classifier, error = load_classifier()
            if error:
                st.error(f"❌ Error loading model: {error}")
                st.info("💡 Make sure you've trained the classifier by running: `python train_classifier.py`")
                st.stop()
            else:
                st.session_state.classifier = classifier
                st.session_state.classifier_loaded = True
                st.success("✅ Classification model loaded successfully!")
    
    # Input area
    st.subheader("Enter Doctor Note")
    
    # Example inputs
    example_notes = {
        "Select an example": "",
        "Example 1: Medication": "Patient reports headache and dizziness. MRI scan recommended. Prescribed Paracetamol 500mg twice daily.",
        "Example 2: Diagnosis": "Patient presents with severe headache and dizziness lasting 3 days. Blood pressure elevated at 150/95. Diagnosis: Tension headache with possible hypertension.",
        "Example 3: Test Results": "MRI brain scan completed. Results show no acute intracranial abnormality. Mild age-related changes observed.",
        "Example 4: Follow-up": "Follow-up appointment scheduled in 2 weeks. Continue current medications. Monitor blood pressure daily."
    }
    
    selected_example = st.selectbox("Or select an example:", list(example_notes.keys()))
    
    # Text input
    input_text = st.text_area(
        "Doctor Note Text:",
        value=example_notes[selected_example],
        height=150,
        placeholder="Enter or paste ANY doctor note here - the system will automatically classify it into Diagnosis, Medication, Test Result, or Follow-up Instruction..."
    )
    
    # Predict button
    if st.button("🔍 Classify", type="primary"):
        if input_text.strip():
            if st.session_state.classifier_loaded:
                with st.spinner("Classifying..."):
                    try:
                        predicted_label, confidence = st.session_state.classifier.predict(input_text)
                        
                        # Get all category probabilities
                        st.session_state.classifier.model.eval()
                        inputs = st.session_state.classifier.tokenizer(
                            input_text,
                            truncation=True,
                            padding=True,
                            max_length=512,
                            return_tensors="pt"
                        )
                        
                        import torch
                        with torch.no_grad():
                            outputs = st.session_state.classifier.model(**inputs)
                            all_probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
                        
                        # Display results
                        st.subheader("🏷 Classification Result")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Predicted Category", predicted_label)
                        with col2:
                            st.metric("Confidence Score", f"{confidence:.2f}")
                        
                        # Display all category scores in a table
                        st.markdown("**Category Confidence Scores:**")
                        
                        # Create DataFrame for better display
                        import pandas as pd
                        category_scores = []
                        category_names = {
                            "Diagnosis": "Diagnosis",
                            "Medication": "Medication",
                            "Test Results": "Test Result",
                            "Follow-up Instructions": "Follow-up Instruction"
                        }
                        
                        for label_id, label_name in sorted(st.session_state.classifier.id2label.items()):
                            display_name = category_names.get(label_name, label_name)
                            score = all_probs[label_id].item()
                            category_scores.append({
                                "Category": display_name,
                                "Confidence Score": f"{score:.2f}",
                                "Status": "✅" if label_name == predicted_label else ""
                            })
                        
                        df_scores = pd.DataFrame(category_scores)
                        st.dataframe(df_scores, use_container_width=True, hide_index=True)
                        
                    except Exception as e:
                        st.error(f"Error during classification: {str(e)}")
            else:
                st.error("Model not loaded. Please check if the model exists.")
        else:
            st.warning("Please enter some text to classify.")

elif task_type == "Text Summarization":
    st.header("📝 Text Summarization")
    st.markdown("Generate concise summaries of **ANY doctor note**")
    st.info("💡 **Tip:** Enter any medical note - short or long - and get an automatic summary!")
    
    # Show model status
    if not summarizer_exists:
        st.warning("⚠️ Trained summarizer model not found!")
        st.info("""
        **To train the summarizer:**
        1. Run `python prepare_data.py` to generate the dataset
        2. Run `python train_summarizer.py` to train the model
        3. Refresh this page after training completes
        """)
        st.stop()
    
    # Load summarizer
    if not st.session_state.summarizer_loaded:
        with st.spinner("Loading summarization model... This may take a moment."):
            summarizer, error = load_summarizer()
            if error:
                st.error(f"❌ Error loading model: {error}")
                st.info("💡 Make sure you've trained the summarizer by running: `python train_summarizer.py`")
                st.stop()
            else:
                st.session_state.summarizer = summarizer
                st.session_state.summarizer_loaded = True
                st.success("✅ Summarization model loaded successfully!")
    
    # Input area
    st.subheader("Enter Doctor Note")
    
    # Example for summarization
    example_long_note = """Patient presents with severe headache and dizziness lasting 3 days. 
Blood pressure elevated at 150/95. Neurological examination normal. 
MRI brain scan recommended to rule out intracranial pathology. 
Prescribed Paracetamol 500mg twice daily for pain management. 
Advised to monitor blood pressure at home. 
Follow-up appointment scheduled in 2 weeks to review progress and MRI results."""
    
    input_text = st.text_area(
        "Doctor Note Text:",
        value=example_long_note,
        height=200,
        placeholder="Enter or paste ANY doctor note here - the system will automatically generate a concise summary..."
    )
    
    # Summary length option
    max_length = st.slider("Maximum Summary Length", min_value=50, max_value=200, value=128, step=10)
    
    # Summarize button
    if st.button("✨ Summarize", type="primary"):
        if input_text.strip():
            if st.session_state.summarizer_loaded:
                with st.spinner("Generating summary..."):
                    try:
                        summary = st.session_state.summarizer.summarize(input_text, max_length=max_length)
                        
                        # Display results
                        st.subheader("🩻 Summary Result")
                        st.success(f'"{summary}"')
                        
                        # Show length comparison
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Original Length", f"{len(input_text.split())} words")
                        with col2:
                            st.metric("Summary Length", f"{len(summary.split())} words")
                        
                    except Exception as e:
                        st.error(f"Error during summarization: {str(e)}")
            else:
                st.error("Model not loaded. Please check if the model exists.")
        else:
            st.warning("Please enter some text to summarize.")

elif task_type == "Batch CSV Processing (Classification)":
    st.header("📊 Batch CSV Processing - Classification")
    st.markdown("Upload a CSV file to **classify** multiple doctor notes at once")
    
    # Show model status
    if not classifier_exists:
        st.warning("⚠️ Trained classifier model not found!")
        st.info("""
        **To train the classifier:**
        1. Run `python prepare_data.py` to generate the dataset
        2. Run `python train_classifier.py` to train the model
        3. Refresh this page after training completes
        """)
        st.stop()
    
    # Load classifier
    if not st.session_state.classifier_loaded:
        with st.spinner("Loading classification model... This may take a moment."):
            classifier, error = load_classifier()
            if error:
                st.error(f"❌ Error loading model: {error}")
                st.stop()
            else:
                st.session_state.classifier = classifier
                st.session_state.classifier_loaded = True
                st.success("✅ Classification model loaded successfully!")
    
    st.subheader("Upload CSV File")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="CSV file should have a column with doctor notes (default: 'Note_Text')"
    )
    
    text_column_name = st.text_input(
        "Column name containing doctor notes:",
        value="Note_Text",
        help="Name of the column in your CSV that contains the doctor notes"
    )
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} records from CSV")
            
            # Preview
            with st.expander("Preview CSV data"):
                st.dataframe(df.head(), use_container_width=True)
            
            if st.button("🚀 Process All Notes", type="primary"):
                if text_column_name not in df.columns:
                    st.error(f"❌ Column '{text_column_name}' not found in CSV.\n\nAvailable columns: {', '.join(df.columns)}")
                else:
                    with st.spinner("Processing notes... This may take a moment."):
                        predictions = []
                        confidences = []
                        
                        category_names = {
                            "Diagnosis": "Diagnosis",
                            "Medication": "Medication",
                            "Test Results": "Test Result",
                            "Follow-up Instructions": "Follow-up Instruction"
                        }
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, text in enumerate(df[text_column_name], 1):
                            try:
                                if pd.isna(text) or str(text).strip() == '':
                                    predictions.append("N/A")
                                    confidences.append(0.0)
                                else:
                                    predicted_label, confidence = st.session_state.classifier.predict(str(text))
                                    display_label = category_names.get(predicted_label, predicted_label)
                                    predictions.append(display_label)
                                    confidences.append(confidence)
                                
                                progress_bar.progress(idx / len(df))
                                status_text.text(f"Processing {idx}/{len(df)} notes...")
                                
                            except Exception as e:
                                predictions.append("Error")
                                confidences.append(0.0)
                        
                        # Add predictions
                        df['Predicted_Category'] = predictions
                        df['Confidence_Score'] = [f"{c:.2f}" for c in confidences]
                        
                        # Reorder columns
                        cols = [col for col in df.columns if col not in ['Predicted_Category', 'Confidence_Score']]
                        if text_column_name in cols:
                            text_idx = cols.index(text_column_name)
                            cols = cols[:text_idx+1] + ['Predicted_Category', 'Confidence_Score'] + cols[text_idx+1:]
                        else:
                            cols = cols + ['Predicted_Category', 'Confidence_Score']
                        df = df[cols]
                        
                        status_text.empty()
                        progress_bar.empty()
                        
                        st.success(f"✅ Processed {len(df)} notes successfully!")
                        
                        # Display results
                        st.subheader("📋 Results")
                        st.dataframe(df, use_container_width=True)
                        
                        # Show summary
                        st.subheader("📊 Summary Statistics")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Total Notes", len(df))
                            st.metric("Successfully Classified", len([p for p in predictions if p != "Error" and p != "N/A"]))
                        with col2:
                            st.metric("Average Confidence", f"{sum(confidences)/len([c for c in confidences if c > 0]):.2f}" if any(c > 0 for c in confidences) else "0.00")
                        
                        # Category distribution
                        st.markdown("**Category Distribution:**")
                        category_counts = pd.Series(predictions).value_counts()
                        st.bar_chart(category_counts)
                        
                        # Download button
                        csv_output = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Classified CSV",
                            data=csv_output,
                            file_name="classified_notes.csv",
                            mime="text/csv"
                        )
                        
        except Exception as e:
            st.error(f"❌ Error processing CSV: {str(e)}")
    else:
        st.info("👆 Upload a CSV file to start batch processing")
        
        # Show example
        with st.expander("📝 Example CSV Format"):
            example_df = pd.DataFrame({
                'Note_Text': [
                    'Patient diagnosed with viral infection.',
                    'Prescribed cough syrup for dry cough.',
                    'Advised X-ray for chest pain.',
                    'Return after 3 days for review.'
                ]
            })
            st.dataframe(example_df)
            st.caption("💡 Your CSV should have at least one column with doctor notes")

elif task_type == "Batch CSV Processing (Summarization)":
    st.header("📊 Batch CSV Processing - Summarization")
    st.markdown("Upload a CSV file to **summarize** multiple doctor notes at once")
    
    # Show model status
    if not summarizer_exists:
        st.warning("⚠️ Trained summarizer model not found!")
        st.info("""
        **To train the summarizer:**
        1. Run `python prepare_data.py` to generate the dataset
        2. Run `python train_summarizer.py` to train the model
        3. Refresh this page after training completes
        """)
        st.stop()
    
    # Load summarizer
    if not st.session_state.summarizer_loaded:
        with st.spinner("Loading summarization model... This may take a moment."):
            summarizer, error = load_summarizer()
            if error:
                st.error(f"❌ Error loading model: {error}")
                st.stop()
            else:
                st.session_state.summarizer = summarizer
                st.session_state.summarizer_loaded = True
                st.success("✅ Summarization model loaded successfully!")
    
    st.subheader("Upload CSV File")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="CSV file should have a column with doctor notes (default: 'Note_Text')",
        key="summarizer_upload"
    )
    
    text_column_name = st.text_input(
        "Column name containing doctor notes:",
        value="Note_Text",
        help="Name of the column in your CSV that contains the doctor notes",
        key="summarizer_column"
    )
    
    max_length = st.slider("Maximum Summary Length", min_value=50, max_value=200, value=128, step=10, key="summarizer_length")
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df)} records from CSV")
            
            # Preview
            with st.expander("Preview CSV data"):
                st.dataframe(df.head(), use_container_width=True)
            
            if st.button("🚀 Summarize All Notes", type="primary", key="summarize_all"):
                if text_column_name not in df.columns:
                    st.error(f"❌ Column '{text_column_name}' not found in CSV.\n\nAvailable columns: {', '.join(df.columns)}")
                else:
                    with st.spinner("Generating summaries... This may take a moment."):
                        summaries = []
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, text in enumerate(df[text_column_name], 1):
                            try:
                                if pd.isna(text) or str(text).strip() == '':
                                    summaries.append("N/A")
                                else:
                                    summary = st.session_state.summarizer.summarize(str(text), max_length=max_length)
                                    summaries.append(summary)
                                
                                progress_bar.progress(idx / len(df))
                                status_text.text(f"Processing {idx}/{len(df)} notes...")
                                
                            except Exception as e:
                                summaries.append(f"Error: {str(e)}")
                        
                        # Add summaries
                        df['Summary'] = summaries
                        
                        # Reorder columns
                        cols = [col for col in df.columns if col != 'Summary']
                        if text_column_name in cols:
                            text_idx = cols.index(text_column_name)
                            cols = cols[:text_idx+1] + ['Summary'] + cols[text_idx+1:]
                        else:
                            cols = cols + ['Summary']
                        df = df[cols]
                        
                        status_text.empty()
                        progress_bar.empty()
                        
                        st.success(f"✅ Processed {len(df)} notes successfully!")
                        
                        # Display results
                        st.subheader("📋 Results")
                        st.dataframe(df, use_container_width=True)
                        
                        # Show summary statistics
                        st.subheader("📊 Summary Statistics")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Total Notes", len(df))
                        with col2:
                            successful = len([s for s in summaries if s != "N/A" and not str(s).startswith("Error")])
                            st.metric("Successfully Summarized", successful)
                        with col3:
                            avg_original = sum(len(str(text).split()) for text in df[text_column_name] if pd.notna(text) and str(text).strip())
                            avg_summary = sum(len(str(s).split()) for s in summaries if s != "N/A" and not str(s).startswith("Error"))
                            if successful > 0 and avg_original > 0:
                                avg_compression = (avg_summary / avg_original * 100)
                                st.metric("Avg. Compression", f"{avg_compression:.1f}%")
                            else:
                                st.metric("Avg. Compression", "N/A")
                        
                        # Download button
                        csv_output = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Summarized CSV",
                            data=csv_output,
                            file_name="summarized_notes.csv",
                            mime="text/csv",
                            key="download_summarized"
                        )
                        
        except Exception as e:
            st.error(f"❌ Error processing CSV: {str(e)}")
    else:
        st.info("👆 Upload a CSV file to start batch summarization")
        
        # Show example
        with st.expander("📝 Example CSV Format"):
            example_df = pd.DataFrame({
                'Note_Text': [
                    'Patient presents with severe headache and dizziness lasting 3 days. Blood pressure elevated at 150/95. Neurological examination normal. MRI brain scan recommended. Prescribed Paracetamol 500mg twice daily.',
                    'The patient has been suffering from throat pain and mild fever for three days. Doctor advised gargling with warm water, prescribed antibiotics, and suggested a review after five days.',
                    'Patient diagnosed with Type 2 diabetes mellitus. Blood glucose levels elevated. Prescribed Metformin 500mg twice daily. Dietary modifications recommended.'
                ]
            })
            st.dataframe(example_df)
            st.caption("💡 Your CSV should have at least one column with doctor notes. Summaries will be added in a new 'Summary' column.")

# Sidebar info
elif task_type == "Disease Information & Patient Tracker":

    st.header("🩺 Disease Information & Patient Tracker")

    # Disease database
    disease_data = {
        "diabetes": {
            "symptoms": [
                "Increased thirst",
                "Frequent urination",
                "Fatigue",
                "Blurred vision"
            ],
            "precautions": [
                "Avoid sugary foods",
                "Exercise regularly",
                "Monitor blood sugar",
                "Maintain healthy diet"
            ]
        },

        "fever": {
            "symptoms": [
                "High body temperature",
                "Headache",
                "Body pain",
                "Weakness"
            ],
            "precautions": [
                "Drink plenty of fluids",
                "Take rest",
                "Use fever medication",
                "Consult doctor if fever persists"
            ]
        },

        "asthma": {
            "symptoms": [
                "Shortness of breath",
                "Wheezing",
                "Chest tightness",
                "Coughing"
            ],
            "precautions": [
                "Avoid dust and smoke",
                "Use inhaler regularly",
                "Exercise carefully",
                "Follow doctor advice"
            ]
        }
    }

    st.subheader("Enter Patient Details")

    name = st.text_input("Patient Name")
    age = st.number_input("Age", 1, 120)
    disease = st.text_input("Enter Disease Name").lower()

    if st.button("Check Disease Information"):

        if disease in disease_data:

            info = disease_data[disease]

            st.subheader("Symptoms")
            for s in info["symptoms"]:
                st.write("•", s)

            st.subheader("Precautions")
            for p in info["precautions"]:
                st.write("•", p)

            # Save patient record
            file_name = "patients.csv"

            if os.path.exists(file_name):
                df = pd.read_csv(file_name)
            else:
                df = pd.DataFrame(columns=["Name", "Age", "Disease"])

            new_patient = pd.DataFrame([[name, age, disease]], columns=["Name", "Age", "Disease"])

            df = pd.concat([df, new_patient], ignore_index=True)
            df.to_csv(file_name, index=False)

            st.success("Patient record saved successfully!")

        else:
            st.error("Disease not found in database")

    # Show statistics
    st.subheader("📊 Patient Statistics")

    if os.path.exists("patients.csv"):
        df = pd.read_csv("patients.csv")

        st.metric("Total Patients", len(df))

        st.subheader("Disease Distribution")
        disease_count = df["Disease"].value_counts()

        st.bar_chart(disease_count)

        st.dataframe(df)

    else:
        st.info("No patient data available yet.")
st.sidebar.markdown("---")
st.sidebar.header("ℹ️ About")
st.sidebar.info("""
This application uses:
- **DistilBERT** for classification
- **T5-small** for summarization

Both models are fine-tuned on doctor notes data.
""")

st.sidebar.markdown("---")
st.sidebar.header("📊 Model Status")
st.sidebar.markdown(f"""
- **Classifier**: {'✅ Trained' if classifier_exists else '❌ Not found'}
- **Summarizer**: {'✅ Trained' if summarizer_exists else '❌ Not found'}
""")

st.sidebar.markdown("---")
st.sidebar.header("📚 Quick Start")
if not classifier_exists or not summarizer_exists:
    st.sidebar.markdown("""
    **First time setup:**
    1. Run `python prepare_data.py`
    2. Run `python train_classifier.py`
    3. Run `python train_summarizer.py`
    
    Or run everything: `python run_all.py`
    """)
else:
    st.sidebar.markdown("""
    ✅ Models are ready!
    
    **Optional:**
    - Export models: `python export_model.py`
    - Test models: `python test_models.py`
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Doctor Notes NLP - AutoML Classification & Summarization System"
    "</div>",
    unsafe_allow_html=True
)