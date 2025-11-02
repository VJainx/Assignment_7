import streamlit as st
import asyncio
import time
import os
import datetime
from perception import extract_perception
from memory import MemoryManager, MemoryItem
from decision import generate_plan
from action import execute_tool
from web_embedder import WebEmbedder
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import base64
from io import BytesIO
from PIL import Image
import requests
from bs4 import BeautifulSoup

# Initialize the WebEmbedder
web_embedder = WebEmbedder()

def log(stage: str, msg: str):
    now = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] [{stage}] {msg}")
    return f"[{now}] [{stage}] {msg}"

max_steps = 5

# Set page config
st.set_page_config(
    page_title="Web Memory Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Add custom CSS for better styling
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #ffffff;
        border-radius: 4px 4px 0px 0px;
        padding: 10px 16px;
        border: 1px solid #e6e9ef;
        border-bottom: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4e8df5;
        color: white;
    }
    .highlight {
        background-color: yellow;
        padding: 2px;
        border-radius: 2px;
    }
    .search-result {
        background-color: white;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 16px;
        border: 1px solid #e6e9ef;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .url-card {
        background-color: white;
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 12px;
        border: 1px solid #e6e9ef;
    }
    .log-container {
        height: 200px;
        overflow-y: auto;
        background-color: #f0f2f5;
        padding: 10px;
        border-radius: 4px;
        font-family: monospace;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'logs' not in st.session_state:
    st.session_state.logs = []
if 'memory_manager' not in st.session_state:
    st.session_state.memory_manager = MemoryManager()
if 'session_id' not in st.session_state:
    st.session_state.session_id = f"session-{int(time.time())}"
if 'indexed_urls' not in st.session_state:
    st.session_state.indexed_urls = []
if 'search_results' not in st.session_state:
    st.session_state.search_results = []
if 'highlighted_content' not in st.session_state:
    st.session_state.highlighted_content = None
if 'final_result' not in st.session_state:
    st.session_state.final_result = None

# Function to add log to session state
def add_log(stage, msg):
    log_entry = log(stage, msg)
    st.session_state.logs.append(log_entry)
    return log_entry

# Function to display logs
def display_logs():
    with st.expander("Logs", expanded=False):
        log_container = st.empty()
        log_text = "\n".join(st.session_state.logs[-50:])  # Show last 50 logs
        log_container.markdown(f"""<div class="log-container">{log_text}</div>""", unsafe_allow_html=True)

# Function to process a URL
def process_url(url):
    try:
        result = web_embedder.process_url(url)
        print(result)
        add_log("web", f"Processed URL: {url}, added {result['added']} chunks")
        st.session_state.indexed_urls = web_embedder.get_all_indexed_urls()
        return result
    except Exception as e:
        error_msg = f"Failed to process URL {url}: {e}"
        add_log("error", error_msg)
        return {"url": url, "status": "error", "added": 0, "error": str(e)}

# Function to search the web index
def search_web(query, top_k=5):
    try:
        results = web_embedder.search(query, top_k)
        add_log("web", f"Search for '{query}' returned {len(results)} results")
        st.session_state.search_results = results
        return results
    except Exception as e:
        error_msg = f"Search failed for '{query}': {e}"
        add_log("error", error_msg)
        return []

# Function to highlight content
def highlight_content(url, query):
    try:
        # Get the webpage content
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Get the search results to find relevant text
        results = web_embedder.search(query, top_k=1)
        
        if not results:
            return {"html": str(soup), "highlighted_text": "No matching content found"}
        
        # Find the text in the page
        snippet = results[0]["snippet"]
        
        # Create a simplified version for display
        simplified_soup = BeautifulSoup("<html><body></body></html>", 'html.parser')
        
        # Add title
        if soup.title:
            title_tag = simplified_soup.new_tag("h1")
            title_tag.string = soup.title.string
            simplified_soup.body.append(title_tag)
        
        # Add highlighted content
        p_tag = simplified_soup.new_tag("p")
        before_text = snippet[:50]  # Text before the highlight
        highlight_text = snippet[50:150]  # Text to highlight
        after_text = snippet[150:]  # Text after the highlight
        
        p_tag.append(before_text)
        highlight_span = simplified_soup.new_tag("span", attrs={"class": "highlight"})
        highlight_span.string = highlight_text
        p_tag.append(highlight_span)
        p_tag.append(after_text)
        
        simplified_soup.body.append(p_tag)
        
        # Add link back to original
        link_tag = simplified_soup.new_tag("p")
        a_tag = simplified_soup.new_tag("a", href=url)
        a_tag.string = "View original page"
        link_tag.append(a_tag)
        simplified_soup.body.append(link_tag)
        
        st.session_state.highlighted_content = str(simplified_soup)
        add_log("web", f"Highlighted content for query '{query}' on {url}")
        
        return {"html": str(simplified_soup), "highlighted_text": snippet}
    except Exception as e:
        error_msg = f"Failed to highlight content: {e}"
        add_log("error", error_msg)
        return {"html": "", "highlighted_text": f"Error: {str(e)}"}

# Async function to run the agent
async def run_agent(user_input, progress_placeholder, log_placeholder, result_placeholder):
    add_log("agent", "Starting agent...")
    
    # Update the UI with the latest logs
    def update_ui():
        log_text = "\n".join(st.session_state.logs[-50:])  # Show last 50 logs
        log_placeholder.markdown(f"""<div class="log-container">{log_text}</div>""", unsafe_allow_html=True)
        if st.session_state.final_result:
            result_placeholder.markdown(f"### Result\n{st.session_state.final_result}")
    
    # Set up MCP server parameters
    server_params = StdioServerParameters(
        command="python",
        args=["example3.py"],
        cwd=os.getcwd()  # Use current directory
    )
    
    try:
        async with stdio_client(server_params) as (read, write):
            add_log("agent", "Connection established, creating session...")
            update_ui()
            
            try:
                async with ClientSession(read, write) as session:
                    add_log("agent", "Session created, initializing...")
                    update_ui()
                    
                    try:
                        await session.initialize()
                        add_log("agent", "MCP session initialized")
                        update_ui()
                        
                        # Get available tools
                        tools_result = await session.list_tools()
                        tools = tools_result.tools
                        tool_descriptions = "\n".join(
                            f"- {tool.name}: {getattr(tool, 'description', 'No description')}"
                            for tool in tools
                        )
                        
                        add_log("agent", f"{len(tools)} tools loaded")
                        update_ui()
                        
                        memory = st.session_state.memory_manager
                        session_id = st.session_state.session_id
                        query = user_input  # Store original intent
                        step = 0
                        
                        while step < max_steps:
                            add_log("loop", f"Step {step + 1} started")
                            update_ui()
                            
                            perception = extract_perception(user_input)
                            add_log("perception", f"Intent: {perception.intent}, Tool hint: {perception.tool_hint}")
                            update_ui()
                            
                            retrieved = memory.retrieve(query=user_input, top_k=3, session_filter=session_id)
                            add_log("memory", f"Retrieved {len(retrieved)} relevant memories")
                            update_ui()
                            
                            plan = generate_plan(perception, retrieved, tool_descriptions=tool_descriptions)
                            add_log("plan", f"Plan generated: {plan}")
                            update_ui()
                            
                            if plan.startswith("FINAL_ANSWER:"):
                                final_answer = plan.replace("FINAL_ANSWER:", "").strip()
                                if final_answer.startswith("[") and final_answer.endswith("]"):
                                    final_answer = final_answer[1:-1]  # Remove brackets
                                add_log("agent", f"✅ FINAL RESULT: {final_answer}")
                                # Store the final answer in session state for persistence
                                st.session_state.final_result = final_answer
                                update_ui()
                                return final_answer
                            
                            try:
                                result = await execute_tool(session, tools, plan)
                                add_log("tool", f"{result.tool_name} returned: {result.result}")
                                update_ui()
                                
                                memory.add(MemoryItem(
                                    text=f"Tool call: {result.tool_name} with {result.arguments}, got: {result.result}",
                                    type="tool_output",
                                    tool_name=result.tool_name,
                                    user_query=user_input,
                                    tags=[result.tool_name],
                                    session_id=session_id
                                ))
                                
                                user_input = f"Original task: {query}\nPrevious output: {result.result}\nWhat should I do next?"
                                
                            except Exception as e:
                                add_log("error", f"Tool execution failed: {e}")
                                update_ui()
                                return f"Error: Tool execution failed: {e}"
                            
                            step += 1
                            # Update progress bar
                            progress_placeholder.progress((step) / max_steps)
                        
                        return "Reached maximum number of steps without a final answer."
                    
                    except Exception as e:
                        add_log("error", f"Session initialization error: {str(e)}")
                        update_ui()
                        return f"Error: Session initialization failed: {e}"
            
            except Exception as e:
                add_log("error", f"Session creation error: {str(e)}")
                update_ui()
                return f"Error: Session creation failed: {e}"
    
    except Exception as e:
        add_log("error", f"Connection error: {str(e)}")
        update_ui()
        return f"Error: Connection failed: {e}"

# Main app layout
st.title("🧠 Web Memory Agent")
st.markdown("Index webpages, search across them, and highlight relevant content using AI.")

# Tabs for different functionalities
tab_agent, tab_ingest, tab_search, tab_view = st.tabs([
    "AI Agent", "Index Webpage", "Search", "View Indexed Pages"
])

# AI Agent Tab
with tab_agent:
    st.header("AI Agent")
    st.markdown("Ask the agent to help you with web-related tasks.")
    
    user_query = st.text_input("What would you like the agent to do?", key="agent_query")
    
    # Create placeholders for real-time updates
    progress_placeholder = st.empty()
    log_placeholder = st.empty()
    result_container = st.container()
    
    # Display existing result if available
    if st.session_state.final_result:
        with result_container:
            st.markdown(f"### Result\n{st.session_state.final_result}")
    
    if st.button("Run Agent", key="run_agent"):
        # Reset progress and result
        progress_bar = progress_placeholder.progress(0)
        
        # Create an expander for logs that's expanded by default
        with st.expander("Live Logs", expanded=True):
            logs_area = st.empty()
        

        result = asyncio.run(run_agent(user_query, progress_placeholder, logs_area, result_container))

        with st.spinner("Agent is working..."):
            progress_placeholder.progress(1.0)
            st.success("Agent completed the task!")
            
            # The result is already updated in real-time by the run_agent function
            # and stored in session state
    
    # Add a button to clear the result
    if st.session_state.final_result and st.button("Clear Result", key="clear_result"):
        st.session_state.final_result = None
        st.experimental_rerun()
    
    # Display logs outside the button click to show them on page load
    with st.expander("All Logs", expanded=False):
        display_logs()

# Ingest Tab
with tab_ingest:
    st.header("Index a Webpage")
    st.markdown("Add a webpage to your knowledge base by providing its URL.")
    
    url = st.text_input("Enter URL to index", key="ingest_url")
    
    if st.button("Fetch & Index", key="fetch_index"):
        with st.spinner("Processing webpage..."):
            result = process_url(url)
            if result["status"] == "processed":
                st.success(f"Successfully indexed {result['title']} ({result['added']} chunks)")
            else:
                st.error(f"Failed to index: {result.get('error', 'Unknown error')}")
    
    display_logs()

# Search Tab
with tab_search:
    st.header("Search Indexed Pages")
    st.markdown("Search across all indexed webpages for relevant information.")
    
    query = st.text_input("Enter search query", key="search_query")
    top_k = st.slider("Number of results", 1, 20, 5, key="top_k")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if st.button("Search", key="search_button"):
            with st.spinner("Searching..."):
                results = search_web(query, top_k)
                if results:
                    st.success(f"Found {len(results)} results")
                else:
                    st.warning("No results found")
    
    with col2:
        if st.button("Highlight in Context", key="highlight_button") and st.session_state.search_results:
            with st.spinner("Highlighting content..."):
                result = st.session_state.search_results[0]
                highlight_result = highlight_content(result["url"], query)
                if highlight_result["html"]:
                    st.success("Content highlighted")
                else:
                    st.error("Failed to highlight content")
    
    # Display search results
    if st.session_state.search_results:
        for i, result in enumerate(st.session_state.search_results):
            with st.container():
                st.markdown(f"""
                <div class="search-result">
                    <h3><a href="{result['url']}" target="_blank">{result['title']}</a></h3>
                    <p><small>{result['url']}</small></p>
                    <p>{result['snippet']}</p>
                    <p><small>Relevance score: {result['score']:.4f}</small></p>
                </div>
                """, unsafe_allow_html=True)
    
    # Display highlighted content
    if st.session_state.highlighted_content:
        st.markdown("### Highlighted Content")
        st.markdown(st.session_state.highlighted_content, unsafe_allow_html=True)
    
    display_logs()

# View Indexed Pages Tab
with tab_view:
    st.header("View Indexed Pages")
    st.markdown("See all the webpages that have been indexed.")
    
    if st.button("Refresh List", key="refresh_list"):
        with st.spinner("Loading indexed URLs..."):
            st.session_state.indexed_urls = web_embedder.get_all_indexed_urls()
    
    # Display indexed URLs
    if st.session_state.indexed_urls:
        for url_data in st.session_state.indexed_urls:
            st.markdown(f"""
            <div class="url-card">
                <h4><a href="{url_data['url']}" target="_blank">{url_data['title']}</a></h4>
                <p><small>{url_data['url']}</small></p>
                <p>Chunks: {url_data['chunks']}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No URLs have been indexed yet. Use the 'Index Webpage' tab to add some.")
    
    display_logs()

# Footer
st.markdown("---")
st.markdown("Web Memory Agent - Built with Streamlit and FAISS")