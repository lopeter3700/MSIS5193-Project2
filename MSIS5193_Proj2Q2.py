
import streamlit as st
import ollama
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup
import time
import re


# Function to extract text from uploaded documents
def extract_text(uploaded_file):

    file_name = uploaded_file.name.lower()
    text = ""

    uploaded_file.seek(0)

    # Plain text file
    if file_name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8", errors="replace")

    # PDF file
    elif file_name.endswith(".pdf"):
        pdf = PdfReader(uploaded_file)

        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"

    # Word file
    elif file_name.endswith(".docx"):
        doc = Document(uploaded_file)

        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"

    # HTML file
    elif file_name.endswith((".html", ".htm")):
        soup = BeautifulSoup(uploaded_file.read(), "html.parser")
        text = soup.get_text(separator="\n", strip=True)

    return text


# Function to extract potential abbreviations using regex
def extract_abbreviations(context):

    # Remove soft hyphens
    context = re.sub(r"\u00ad\s*", "", context)

    # Replace line breaks and extra spaces
    context = re.sub(r"\s+", " ", context)

    # Identify potential abbreviations
    pattern = r"\((?=[A-Za-z0-9-]*[A-Z][A-Za-z0-9-]*[A-Z])[A-Za-z][A-Za-z0-9-]{1,19}\)"

    results = []

    # Extract abbreviations and their surrounding text
    for match in re.finditer(pattern, context):

        start = max(0, match.start() - 150)
        end = match.end()

        results.append(context[start:end])

    # Remove duplicate excerpts
    results = list(dict.fromkeys(results))

    return "\n".join(results)


# Function to communicate with Llama
def call_llama(prompt):

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        options={
            "temperature": 0.1,
            "num_ctx": 16384,
            "num_predict": 2048
        }
    )

    return response["message"]["content"]


# Question 1: Function to answer the user's question
def generate_response(question, context):

    if context.strip():

        prompt = f"""
        You are an assistant that analyzes documents.

        Use the following document to answer the user's
        question.

        Answer the specific question asked by the user.

        If the answer cannot be found in the document,
        indicate that the information is not available.

        Do not generate an abbreviation index unless
        the user specifically requests one.

        DOCUMENT START
        {context}
        DOCUMENT END

        USER QUESTION:
        {question}
        """

    else:
        prompt = question

    return call_llama(prompt)


# Question 2: Function to generate an abbreviation index
def generate_abbreviation_index(context):

    # Extract potential abbreviations using regex
    abbreviations = extract_abbreviations(context)

    if not abbreviations:
        return "No abbreviations were identified in this document."

    # Ask Llama to refine the abbreviation definitions
    prompt = f"""
    The following excerpts were extracted from a
    document using regular expressions.

    EXCERPTS START
    {abbreviations}
    EXCERPTS END

    Create an accurate abbreviation index.

    Follow these instructions:

    1. Identify abbreviations and their full terms.
    2. Include only abbreviations explicitly defined
       in the provided excerpts.
    3. Remove unnecessary surrounding words.
    4. Exclude mathematical variables, stock symbols,
       equation numbers, and personal names.
    5. Remove duplicate abbreviations.
    6. Sort alphabetically by abbreviation.
    7. Do not invent abbreviations or definitions.
    8. Preserve the terminology used in the document.
    9. Return only the abbreviation entries.
    10. Do not include a title or introductory paragraph.
    11. Place each abbreviation and its full term on
        a separate line.
    12. Begin each entry with a hyphen and a space.

    Use the format:

    - ABBR: full term

    If no valid abbreviations are found, return:
    No abbreviations were identified in this document.
    """

    return call_llama(prompt)


# Create the Streamlit web interface
st.set_page_config(
    page_title="My LLM App",
    page_icon="🤖"
)

st.title("Input to AI")


# Question input
question = st.text_input("Enter your question:")


# Optional document upload
uploaded_file = st.file_uploader(
    "Upload attachment:",
    type=["txt", "pdf", "docx", "html", "htm"]
)


# Generate response when button is clicked
if st.button("Generate Response"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            context = ""

            # Extract text from uploaded document
            if uploaded_file is not None:

                context = extract_text(uploaded_file)

                if not context.strip():
                    st.warning("No readable text found in the document.")
                    st.stop()

            # Start timer
            start_time = time.time()

            # Generate the answer to the user's question
            with st.spinner("Generating AI response...", show_time=True):

                answer = generate_response(question, context)

            # Display the answer
            st.header("AI Response:")
            st.markdown(answer)

            # Automatically generate an abbreviation index
            # whenever a document is uploaded
            if uploaded_file is not None:

                with st.spinner(
                    "Generating abbreviation index...",
                    show_time=True
                ):

                    index = generate_abbreviation_index(context)

                # Display the abbreviation index separately
                st.divider()
                st.subheader("Abbreviation Index")

                # Display each abbreviation on its own line
                for line in index.splitlines():

                    if line.strip():
                        st.markdown(line.strip())

            # Stop timer
            end_time = time.time()

            # Display total processing time
            st.caption(
                f"Total processing time: {end_time - start_time:.2f} seconds"
            )

        except Exception as e:
            st.error(f"An error occurred: {e}")
