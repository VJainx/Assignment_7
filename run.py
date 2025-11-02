#!/usr/bin/env python3
"""
Run script for the Web Memory Agent application.
This script provides a command-line interface to start the application.
"""

import os
import sys
import argparse
import subprocess
import webbrowser
import time

def check_dependencies():
    """Check if all dependencies are installed"""
    try:
        import streamlit
        import faiss
        import requests
        import bs4
        import dotenv
        import google.generativeai
        import numpy
        import pydantic
        import PIL
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Please install all dependencies with: pip install -r requirements.txt")
        return False

def run_streamlit(port=8501):
    """Run the Streamlit application"""
    print(f"Starting Web Memory Agent on port {port}...")
    
    # Check if the port is available
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(('localhost', port))
        s.close()
    except socket.error:
        print(f"Port {port} is already in use. Please choose a different port.")
        return False
    
    # Start Streamlit
    cmd = [sys.executable, "-m", "streamlit", "run", "web_app.py", "--server.port", str(port)]
    process = subprocess.Popen(cmd)
    
    # Wait for Streamlit to start
    print("Waiting for Streamlit to start...")
    time.sleep(3)
    
    # Open browser
    url = f"http://localhost:{port}"
    print(f"Opening browser at {url}")
    webbrowser.open(url)
    
    try:
        # Keep the script running
        process.wait()
    except KeyboardInterrupt:
        print("Stopping Web Memory Agent...")
        process.terminate()
    
    return True

def run_tests():
    """Run the test suite"""
    print("Running tests...")
    import unittest
    from test_system import TestWebEmbedder
    
    # Run the tests
    suite = unittest.TestLoader().loadTestsFromTestCase(TestWebEmbedder)
    result = unittest.TextTestRunner().run(suite)
    
    return result.wasSuccessful()

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Web Memory Agent")
    parser.add_argument("--port", type=int, default=8501, help="Port to run Streamlit on")
    parser.add_argument("--test", action="store_true", help="Run tests")
    args = parser.parse_args()
    
    # Check dependencies
    if not check_dependencies():
        return 1
    
    # Run tests if requested
    if args.test:
        success = run_tests()
        return 0 if success else 1
    
    # Run Streamlit
    success = run_streamlit(args.port)
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())