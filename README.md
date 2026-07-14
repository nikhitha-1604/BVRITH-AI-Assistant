# 🎓 BVRIT Hyderabad FAQ Assistant & 8D Evaluator (Python Streamlit Edition)

This is a professional-grade, strictly grounded RAG (Retrieval-Augmented Generation) FAQ Assistant and Automated 8-Dimension Evaluation Dashboard for **BVRIT Hyderabad College of Engineering for Women**. It is built entirely in **Python** using **Streamlit** and the modern **Google GenAI SDK**.

---

## 🚀 How to Download the Project from AI Studio

1. In the **Google AI Studio Build** interface, look at the top right header menu.
2. Click the **Export / Settings** gear icon (or the Share/Export options depending on the current UI layout).
3. Select **Download as ZIP** or **Export to GitHub**.
4. Save the file to your computer and extract the contents to a folder.

---

## 💻 How to Run the App in VS Code (Local Environment)

Follow these step-by-step instructions to run the application on your computer:

### Step 1: Open the Project in VS Code
1. Open **Visual Studio Code**.
2. Click **File > Open Folder...** and select the extracted folder containing the project files.

### Step 2: Open the Integrated Terminal
- Open a terminal in VS Code by pressing ``Ctrl + ` `` (Windows/Linux) or ``Cmd + ` `` (Mac), or selecting **Terminal > New Terminal** from the top menu.

### Step 3: Create and Activate a Virtual Environment
Create an isolated environment to avoid package conflicts, then activate it according to your operating system and terminal shell:

**1. Create the virtual environment:**
```bash
# Windows (any terminal) or macOS/Linux
python -m venv venv
```

**2. Activate the virtual environment:**

*   **On Windows:**
    *   **If using PowerShell (VS Code Default):**
        ```powershell
        # Note: If you get an ExecutionPolicy restriction error, run: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
        .\venv\Scripts\Activate.ps1
        ```
    *   **If using Command Prompt (cmd):**
        ```cmd
        .\venv\Scripts\activate.bat
        ```
    *   **If using Git Bash:**
        ```bash
        source venv/Scripts/activate
        ```

*   **On macOS / Linux:**
    ```bash
    source venv/bin/activate
    ```

### Step 4: Install Dependencies
Install **Streamlit** and the **Google GenAI** library:

```bash
pip install streamlit google-genai
```

### Step 5: Configure your Gemini API Key
To query Gemini models, you need a Gemini API key. 
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/).
2. Set the key as an environment variable in your terminal:

**On Windows (Command Prompt):**
```cmd
set GEMINI_API_KEY=your_actual_api_key_here
```

**On Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your_actual_api_key_here"
```

**On macOS / Linux:**
```bash
export GEMINI_API_KEY="your_actual_api_key_here"
```

### Step 6: Start the Streamlit Application
Run the Streamlit server:

```bash
streamlit run app.py
```

Streamlit will compile the application and open it automatically in your browser (usually at `http://localhost:8501`).

---

## 🛠️ Project Structure

- **`app.py`**: The main Streamlit entry point. Contains the chat interface, keyword retriever, evaluation test definitions, and bento-grid evaluation statistics.
- **`knowledge_base.py`**: A structured database containing the 17 index blocks, sections, subsections, and page numbers of official BVRIT Hyderabad documentation.
- **`package.json`**: Holds developer settings for AI Studio hosting.

---

## 🎛️ App Features

1. **Strictly Grounded RAG Chatbot**: Uses simple keyword semantic lookup to retrieve relevant chunks and instructs Gemini to strictly refuse out-of-scope inquiries using a custom refusal badge.
2. **Automated 8D Evaluation Dashboard**: Programmatically evaluates the RAG pipeline against **20 high-fidelity test cases** across all major QA dimensions: Grounding, Completeness, Out-of-Scope Refusal, Citation Accuracy, Retrieval Precision, Formatting, Factuality, and Latency.
3. **RAGAS Metric Indicators**: Custom horizontals measuring Faithfulness, Answer Relevancy, Context Precision, and Context Recall.
