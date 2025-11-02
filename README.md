# Web Memory Agent

A Streamlit-based agentic AI application that processes web pages, creates embeddings, builds a FAISS index, and enables semantic search with content highlighting.

## Features

- **Web Page Indexing**: Process and index web pages for later retrieval
- **Semantic Search**: Search across indexed web pages using natural language
- **Content Highlighting**: Highlight relevant content in search results
- **AI Agent**: Interact with an AI agent to help with web-related tasks
- **FAISS Integration**: Fast and efficient similarity search using Facebook AI Similarity Search

## Architecture

The application follows an agent-based architecture with the following modules:

- **Perception**: Extracts intent, entities, and tool hints from user input
- **Memory**: Manages a FAISS index for storing and retrieving memory items
- **Decision**: Generates plans based on perception and memory
- **Action**: Executes tools based on the generated plans
- **Web Embedder**: Processes web pages and creates embeddings

## Setup

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. Set up environment variables:

Create a `.env` file with the following variables:

```
GEMINI_API_KEY=your_gemini_api_key
```

3. Run the application:

```bash
streamlit run web_app.py
```

## Usage

### AI Agent

Use the AI Agent tab to interact with the agent. You can ask it to:
- Index a webpage
- Search for information
- List indexed URLs
- Highlight content on a webpage

Example queries:
- "Index this webpage: https://example.com"
- "Search for information about climate change"
- "Show me all the websites I've indexed"
- "Find information about renewable energy and highlight it"

### Manual Operations

You can also perform operations manually using the other tabs:

1. **Index Webpage**: Add a webpage to your knowledge base
2. **Search**: Search across indexed webpages
3. **View Indexed Pages**: See all indexed webpages

## How It Works

1. **Web Page Processing**:
   - The application fetches the HTML content of a webpage
   - It extracts the text content using BeautifulSoup
   - The text is chunked into smaller pieces with overlap
   - Each chunk is converted to an embedding vector using the embedding model
   - The embeddings are stored in a FAISS index for efficient similarity search

2. **Search**:
   - The search query is converted to an embedding vector
   - The FAISS index finds the most similar chunks to the query
   - The results are displayed with relevant metadata

3. **Highlighting**:
   - When highlighting is requested, the application finds the most relevant chunk
   - It creates a simplified version of the webpage with the relevant content highlighted
   - For external pages, it can inject a JavaScript that highlights the content on the original page

4. **AI Agent**:
   - The agent uses the perception module to understand the user's intent
   - It retrieves relevant information from memory
   - It generates a plan using the decision module
   - It executes the plan using the action module
   - It continues this loop until it reaches a final answer or the maximum number of steps

## File Structure

- `web_app.py`: Main Streamlit application
- `web_embedder.py`: Web page processing and embedding generation
- `agent.py`: Main agent loop
- `perception.py`: Intent extraction
- `memory.py`: Memory management
- `decision.py`: Plan generation
- `action.py`: Tool execution
- `models.py`: Data models
- `highlight.js`: JavaScript for highlighting content on external pages

## Dependencies

- Streamlit: Web interface
- FAISS: Similarity search
- BeautifulSoup: HTML parsing
- Requests: HTTP requests
- Google Generative AI: LLM for perception and decision
- Pydantic: Data validation
- MCP: Model Context Protocol for tool execution

## Future Improvements

- Chrome extension integration for direct indexing from the browser
- Improved highlighting with context-aware highlighting
- Support for PDF and other document formats
- User authentication and multi-user support
- Customizable embedding models