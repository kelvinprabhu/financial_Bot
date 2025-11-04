# Simple Finance Chatbot with PDF Support (Avoiding Pydantic Issues)

import os
import requests
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer
import PyPDF2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Simple PDF Extractor
class SimplePDFExtractor:
    def extract_from_pdf(self, pdf_path: str) -> List[str]:
        """Extract text from PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text_chunks = []
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    if text.strip():
                        # Clean and chunk the text
                        clean_text = ' '.join(text.split())
                        if len(clean_text) > 100:  # Only keep substantial text
                            text_chunks.append(f"PDF {os.path.basename(pdf_path)} (Page {page_num + 1}): {clean_text}")
                
                print(f"✅ Extracted {len(text_chunks)} pages from {os.path.basename(pdf_path)}")
                return text_chunks
                
        except Exception as e:
            print(f"❌ Error extracting PDF {pdf_path}: {e}")
            return []

# Simple News Fetcher
class SimpleNewsFetcher:
    def get_finance_news(self) -> List[str]:
        """Get mock financial news (replace with real API calls)"""
        # Mock news - replace with actual API calls to free news sources
        news_items = [
            "Federal Reserve keeps interest rates steady at 5.25-5.50% range amid inflation concerns. The decision reflects ongoing economic uncertainties and labor market strength.",
            
            "Stock markets show mixed performance with technology stocks gaining 1.2% while banking sector declines 0.8%. Investors await quarterly earnings reports.",
            
            "Inflation rate drops to 3.2% year-over-year, below economist expectations of 3.5%. Core inflation remains elevated at 3.8% excluding food and energy costs.",
            
            "Unemployment rate holds steady at 3.7% with 180,000 new jobs added last month. Job growth concentrated in healthcare and professional services sectors.",
            
            "Bitcoin volatility continues with price swinging between $42,000 and $45,000. Regulatory developments and institutional adoption drive market sentiment."
        ]
        
        return [f"Financial News: {item}" for item in news_items]

# Simple Text Processor
class SimpleTextProcessor:
    def __init__(self):
        """Initialize OpenLLaMA RAG with embedder + language model"""
        print("🔄 Loading embedding model...")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model ready!")

        print("🔄 Loading language model...")
        model_name = "meta-llama/Llama-3.2-1B"   # ✅ free to use model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16, use_auth_token=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        print("✅ Language model ready!")
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for texts"""
        return self.embedder.encode(texts)
    
    def generate_response(self, prompt: str, context: str) -> str:
        """Generate response using LLaMA Small for RAG"""
        try:
            # Instruction-style prompt
            full_prompt = f"""
            [INST] <<SYS>>
            You are an AI that provides clear, concise financial advice based only on the given context.
            If the context is insufficient, respond with: "I need more information."
            <</SYS>>

            Context: {context[:800]}
            Question: {prompt}
            [/INST]
            """

            inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    do_sample=True
                )

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract after [/INST]
            if "[/INST]" in response:
                answer = response.split("[/INST]")[-1].strip()
            else:
                answer = response.strip()

            # Clean up short/empty response
            if not answer or len(answer) < 20:
                return self._get_fallback_response(prompt)

            # Limit to ~4 sentences for concise output
            sentences = answer.split('.')
            if len(sentences) > 4:
                answer = '. '.join(sentences[:4]) + '.'

            return answer

        except Exception as e:
            print(f"Generation error: {e}")
            return self._get_fallback_response(prompt)
    

    def _get_fallback_response(self, prompt: str) -> str:
        """Provide fallback responses based on keywords"""
        prompt_lower = prompt.lower()
        
        if any(word in prompt_lower for word in ['save', 'saving', 'emergency']):
            return "For savings, consider building an emergency fund with 3-6 months of expenses in a high-yield savings account. Start with small, regular contributions and automate your savings."
        
        elif any(word in prompt_lower for word in ['invest', 'investment', 'stock']):
            return "For investing, start with diversified index funds or ETFs. Consider your risk tolerance and time horizon. Dollar-cost averaging can help reduce market timing risk."
        
        elif any(word in prompt_lower for word in ['credit', 'loan', 'debt']):
            return "For credit management, pay bills on time, keep utilization below 30%, and pay off high-interest debt first. Consider debt consolidation if you have multiple high-rate debts."
        
        elif any(word in prompt_lower for word in ['budget', 'expense', 'money']):
            return "For budgeting, try the 50/30/20 rule: 50% for needs, 30% for wants, 20% for savings and debt repayment. Track your expenses to identify areas for improvement."
        
        else:
            return "I can help with financial planning, investments, budgeting, credit management, and savings strategies. What specific area would you like to explore?"

# Simple Vector Search
class SimpleVectorStore:
    def __init__(self, texts: List[str], embedder):
        self.texts = texts
        self.embeddings = embedder.get_embeddings(texts)
        print(f"✅ Created vector store with {len(texts)} documents")
    
    def search(self, query: str, embedder, top_k: int = 3) -> List[str]:
        """Find most relevant texts for query"""
        query_embedding = embedder.get_embeddings([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top_k most similar
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [self.texts[i] for i in top_indices if similarities[i] > 0.1]

# Main Simple Chatbot
class SimplePDFFinanceChatbot:
    def __init__(self, pdf_paths: List[str] = None):
        print("🚀 Initializing Simple PDF Finance Chatbot...")
        print("=" * 50)
        
        # Initialize components
        self.pdf_extractor = SimplePDFExtractor()
        self.news_fetcher = SimpleNewsFetcher()
        self.processor = SimpleTextProcessor()
        
        # Build knowledge base
        self.build_knowledge_base(pdf_paths or [])
        
        print("=" * 50)
        print("✅ Chatbot ready! Ask your finance questions!")
        print("=" * 50)
    
    def build_knowledge_base(self, pdf_paths: List[str]):
        """Build knowledge base from various sources"""
        all_texts = []
        
        # Base finance knowledge
        base_knowledge = [
            "Banking: Banks offer checking, savings, loans, and credit cards. Compare fees, interest rates, and services when choosing a bank.",
            
            "Investing: Diversification reduces risk. Index funds offer broad market exposure. Start investing early to benefit from compound interest.",
            
            "Personal Finance: Budget using 50/30/20 rule. Build emergency fund. Pay off high-interest debt before investing.",
            
            "Credit: Credit scores range 300-850. Pay on time, keep utilization low. Good credit gets better loan rates.",
            
            "Insurance: Protects against financial losses. Types include health, auto, home, life. Match coverage to your needs and budget."
        ]
        
        all_texts.extend(base_knowledge)
        print(f"📚 Added {len(base_knowledge)} base finance topics")
        
        # Add PDF content
        if pdf_paths:
            for pdf_path in pdf_paths:
                if os.path.exists(pdf_path):
                    pdf_texts = self.pdf_extractor.extract_from_pdf(pdf_path)
                    all_texts.extend(pdf_texts)
                else:
                    print(f"⚠️  PDF not found: {pdf_path}")
        
        # Add financial news
        news_texts = self.news_fetcher.get_finance_news()
        all_texts.extend(news_texts)
        print(f"📰 Added {len(news_texts)} financial news items")
        
        # Create vector store
        print("🔍 Building search index...")
        self.vector_store = SimpleVectorStore(all_texts, self.processor)
    
    def ask(self, question: str) -> Dict:
        """Ask a question and get response"""
        try:
            # Find relevant context
            relevant_texts = self.vector_store.search(question, self.processor, top_k=3)
            context = " ".join(relevant_texts)
            
            # Generate response
            answer = self.processor.generate_response(question, context)
            
            return {
                'answer': answer,
                'context_found': len(relevant_texts) > 0,
                'sources_count': len(relevant_texts)
            }
            
        except Exception as e:
            print(f"Error processing question: {e}")
            return {
                'answer': "I can help with financial questions about banking, investing, budgeting, and personal finance. Please try rephrasing your question.",
                'context_found': False,
                'sources_count': 0
            }
    
    def add_pdf(self, pdf_path: str):
        """Add a new PDF to the knowledge base"""
        if os.path.exists(pdf_path):
            new_texts = self.pdf_extractor.extract_from_pdf(pdf_path)
            if new_texts:
                # Rebuild vector store with new texts
                current_texts = self.vector_store.texts + new_texts
                self.vector_store = SimpleVectorStore(current_texts, self.processor)
                print(f"✅ Added PDF: {os.path.basename(pdf_path)}")
            else:
                print(f"⚠️  No text extracted from {pdf_path}")
        else:
            print(f"❌ PDF not found: {pdf_path}")

# CLI Interface
def simple_cli():
    print("💰 Simple PDF Finance Chatbot")
    print("=" * 40)
    
    # Get PDF paths
    pdf_paths = []
    print("📄 Add PDF files (press Enter to skip):")
    while True:
        pdf_path = input("PDF path (or 'done'): ").strip()
        if pdf_path.lower() in ['done', '']:
            break
        if os.path.exists(pdf_path):
            pdf_paths.append(pdf_path)
            print(f"✅ Added: {os.path.basename(pdf_path)}")
        else:
            print(f"❌ File not found: {pdf_path}")
    
    # Initialize chatbot
    bot = SimplePDFFinanceChatbot(pdf_paths)
    
    print("\n💡 Commands:")
    print("- Ask any finance question")
    print("- Type 'add pdf' to add more PDFs")
    print("- Type 'quit' to exit")
    print()
    
    while True:
        question = input("You: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("👋 Thank you for using the Finance Chatbot!")
            break
        
        elif question.lower() == 'add pdf':
            pdf_path = input("Enter PDF path: ").strip()
            bot.add_pdf(pdf_path)
        
        elif question:
            print("🤔 Thinking...")
            response = bot.ask(question)
            print(f"\n🤖 Bot: {response['answer']}")
            
            if response['context_found']:
                print(f"📊 (Used {response['sources_count']} relevant sources)")
            
            print("-" * 40)

# Web Interface
def simple_web():
    st.set_page_config(page_title="Simple PDF Finance Chatbot", page_icon="💰")
    st.title("💰 Simple PDF Finance Chatbot")
    
    # Sidebar for file upload
    with st.sidebar:
        st.header("📄 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True
        )
    
    # Initialize chatbot
    if 'chatbot' not in st.session_state:
        with st.spinner("🔄 Loading chatbot..."):
            # Handle uploaded files
            pdf_paths = []
            if uploaded_files:
                for uploaded_file in uploaded_files:
                    # Save temporarily
                    temp_path = f"temp_{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getvalue())
                    pdf_paths.append(temp_path)
            
            st.session_state.chatbot = SimplePDFFinanceChatbot(pdf_paths)
        
        st.success("✅ Chatbot ready!")
    
    # Chat interface
    st.subheader("💬 Ask Your Finance Questions")
    
    question = st.text_input("Your question:", placeholder="e.g., How should I start investing?")
    
    if st.button("Ask", type="primary") and question:
        with st.spinner("🤔 Thinking..."):
            response = st.session_state.chatbot.ask(question)
        
        st.write("**Answer:**")
        st.write(response['answer'])
        
        if response['context_found']:
            st.info(f"ℹ️ Response based on {response['sources_count']} relevant sources from your documents and financial knowledge base.")
    
    # Example questions
    with st.expander("💡 Example Questions"):
        examples = [
            "How much should I save for an emergency fund?",
            "What's the difference between stocks and bonds?",
            "How can I improve my credit score?",
            "What should I know about investing in index funds?",
            "How do I create a budget?"
        ]
        for example in examples:
            if st.button(example, key=example):
                st.text_input("Your question:", value=example, key="example_input")

# Main execution
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "web":
        simple_web()
    else:
        simple_cli()