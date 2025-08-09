# Government Schemes Chatbot

A conversational AI chatbot that helps users discover and understand various government schemes. The chatbot uses advanced natural language processing and vector search to provide accurate and relevant information about government schemes.

## Features

- **Natural Language Understanding**: Uses Google's Gemini Pro model for understanding and responding to user queries
- **Vector Search**: Implements ChromaDB with HNSW for efficient similarity search
- **Web Integration**: Can retrieve and process information from government websites
- **Eligibility Checking**: Helps users determine if they qualify for specific schemes
- **User-Friendly Interface**: Built with Streamlit for an intuitive web interface

## Prerequisites

- Python 3.8 or higher
- Google API Key for Gemini Pro
- Internet connection for web scraping

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Government-Schemes-Chatbot.git
cd Government-Schemes-Chatbot
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the root directory and add your Google API key:
```
GOOGLE_API_KEY=your_api_key_here
```

## Usage

1. Initialize the database:
```bash
python src/init_db.py
```

2. Run the chatbot:
```bash
streamlit run src/chatbot.py
```

3. Open your web browser and navigate to the URL shown in the terminal (typically http://localhost:8501)

## Project Structure

```
Government-Schemes-Chatbot/
├── src/
│   ├── chatbot.py          # Main Streamlit application
│   ├── model.py            # Core AI and vector search functionality
│   ├── init_db.py          # Database initialization
│   └── Embedding.py        # Text embedding generation
├── data/
│   └── myschemes_scraped.json  # Scraped government scheme data
├── vector_store/           # Persistent vector database
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Technologies Used

- **Streamlit**: Web application framework
- **Google Gemini Pro**: Large language model for natural language understanding
- **ChromaDB**: Vector database for efficient similarity search
- **HNSWlib**: Approximate nearest neighbor search algorithm
- **Sentence Transformers**: Text embedding generation
- **BeautifulSoup4**: Web scraping
- **Selenium**: Web automation for dynamic content

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Government of India for providing scheme information
- Google for the Gemini Pro API
- The open-source community for the various libraries used in this project 