from typing import Dict, Any, Union
from pydantic import BaseModel
from mcp import ClientSession
import ast
from web_embedder import WebEmbedder

# Initialize the WebEmbedder
web_embedder = WebEmbedder()

# Optional: import log from agent if shared, else define locally
try:
    from agent import log
except ImportError:
    import datetime
    def log(stage: str, msg: str):
        now = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{now}] [{stage}] {msg}")


class ToolCallResult(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]
    result: Union[str, list, dict]
    raw_response: Any


def parse_function_call(response: str) -> tuple[str, Dict[str, Any]]:
    """Parses FUNCTION_CALL string into tool name and arguments."""
    try:
        if not response.startswith("FUNCTION_CALL:"):
            raise ValueError("Not a valid FUNCTION_CALL")

        _, function_info = response.split(":", 1)
        parts = [p.strip() for p in function_info.split("|")]
        func_name, param_parts = parts[0], parts[1:]

        result = {}
        for part in param_parts:
            if "=" not in part:
                raise ValueError(f"Invalid param: {part}")
            key, value = part.split("=", 1)

            try:
                parsed_value = ast.literal_eval(value)
            except Exception:
                parsed_value = value.strip()

            # Handle nested keys
            keys = key.split(".")
            current = result
            for k in keys[:-1]:
                current = current.setdefault(k, {})
            current[keys[-1]] = parsed_value

        log("parser", f"Parsed: {func_name} → {result}")
        return func_name, result

    except Exception as e:
        log("parser", f"❌ Failed to parse FUNCTION_CALL: {e}")
        raise


async def execute_tool(session: ClientSession, tools: list[Any], response: str) -> ToolCallResult:
    """Executes a FUNCTION_CALL via MCP tool session."""
    try:
        tool_name, arguments = parse_function_call(response)

        tool = next((t for t in tools if t.name == tool_name), None)
        if not tool:
            raise ValueError(f"Tool '{tool_name}' not found in registered tools")

        log("tool", f"⚙️ Calling '{tool_name}' with: {arguments}")
        result = await session.call_tool(tool_name, arguments=arguments)

        if hasattr(result, 'content'):
            if isinstance(result.content, list):
                out = [getattr(item, 'text', str(item)) for item in result.content]
            else:
                out = getattr(result.content, 'text', str(result.content))
        else:
            out = str(result)

        log("tool", f"✅ {tool_name} result: {out}")
        return ToolCallResult(
            tool_name=tool_name,
            arguments=arguments,
            result=out,
            raw_response=result
        )

    except Exception as e:
        log("tool", f"⚠️ Execution failed for '{response}': {e}")
        raise

# Web operation tools

async def process_url(url: str) -> Dict[str, Any]:
    """Process a URL, extract text, and add to index"""
    try:
        result = web_embedder.process_url(url)
        log("web", f"Processed URL: {url}, added {result['added']} chunks")
        return result
    except Exception as e:
        log("web", f"⚠️ Failed to process URL {url}: {e}")
        return {"url": url, "status": "error", "added": 0, "error": str(e)}

async def search_web(query: str, top_k: int = 5) -> Dict[str, Any]:
    """Search for similar content to the query"""
    try:
        results = web_embedder.search(query, top_k)
        log("web", f"Search for '{query}' returned {len(results)} results")
        return {"results": results}
    except Exception as e:
        log("web", f"⚠️ Search failed for '{query}': {e}")
        return {"results": []}

async def list_indexed_urls() -> Dict[str, Any]:
    """Get list of all indexed URLs with counts"""
    try:
        urls = web_embedder.get_all_indexed_urls()
        log("web", f"Listed {len(urls)} indexed URLs")
        return {"urls": urls}
    except Exception as e:
        log("web", f"⚠️ Failed to list indexed URLs: {e}")
        return {"urls": []}

async def highlight_content(url: str, query: str) -> Dict[str, Any]:
    """Highlight content in a webpage based on a query"""
    try:
        from bs4 import BeautifulSoup
        import requests
        import re

        # Get the webpage content
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Get the search results to find relevant text
        results = web_embedder.search(query, top_k=1)
        
        if not results:
            return {"html": str(soup), "highlighted_text": "No matching content found"}
        
        # Find the text in the page
        snippet = results[0]["snippet"]
        
        # Create a regex pattern that's flexible enough to find the text
        # even if there are small differences (like whitespace)
        pattern = re.escape(snippet[:50])  # Use first 50 chars as anchor
        pattern = pattern.replace(r"\ ", r"\s+")  # Allow flexible whitespace
        
        # Find all text nodes in the HTML
        texts = []
        for element in soup.find_all(text=True):
            if element.parent.name not in ['script', 'style', 'meta', 'link']:
                texts.append((element, str(element)))
        
        # Try to find the matching text
        highlighted_text = "No exact match found"
        for element, text in texts:
            if re.search(pattern, text, re.IGNORECASE):
                # Highlight the text by wrapping it in a span
                highlighted = text.replace(snippet, f'<span style="background-color: yellow">{snippet}</span>')
                element.replace_with(BeautifulSoup(highlighted, 'html.parser'))
                highlighted_text = snippet
                break
        
        return {"html": str(soup), "highlighted_text": highlighted_text}
    except Exception as e:
        log("web", f"⚠️ Failed to highlight content: {e}")
        return {"html": "", "highlighted_text": f"Error: {str(e)}"}
