# RAG Chatbot - CPU (GPT-Neo 1.3B)
See backend/requirements.txt for Python packages.
Quick steps:
1. python -m venv venv
2. source venv/bin/activate
3. pip install -r backend/requirements.txt
4. python backend/ingestion/ingest_docs.py --docs_folder ./docs_example --output ./backend/faiss_index
5. cd backend
6. python manage.py migrate
7. python manage.py runserver
8. streamlit run ../streamlit_app/app.py
