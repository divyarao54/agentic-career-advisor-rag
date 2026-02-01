"""Main script to run the Career Recommendation System"""
import os
import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.append(str(Path(__file__).parent / "src"))

def setup_environment():
    """Setup environment and check requirements"""
    print("🚀 Setting up Career Recommendation System...")
    
    # Check data directory
    data_dir = Path("data")
    if not data_dir.exists():
        print("❌ 'data' directory not found!")
        print("Please create a 'data' directory and add your CSV files:")
        print("1. AI-based-Career-Recommendation-System.csv")
        print("2. Career_QA_Dataset.csv")
        print("3. Career_Dataset_CS.xlsx")
        print("4. karierewege_train.csv")
        return False
    
    # Check required files
    required_files = [
        "AI-based-Career-Recommendation-System.csv",
        "Career_QA_Dataset.csv",
        "Career_Dataset_CS.xlsx",
        "karierewege_train.csv"
    ]
    
    missing_files = []
    for file in required_files:
        if not (data_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        return False
    
    # Check .env file
    env_file = Path(".env")
    if not env_file.exists():
        print("⚠️  .env file not found. Creating template...")
        with open(".env", "w") as f:
            f.write("""# Hugging Face API Token
HUGGINGFACEHUB_API_TOKEN=your_hf_token_here

# Configuration
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL=google/flan-t5-large

# Audio Settings
AUDIO_LANGUAGE=en-US
TTS_SPEED=normal
""")
        print("✅ Created .env template. Please update with your Hugging Face token!")
    
    return True

def build_vector_store():
    """Build vector store from data"""
    print("\n🏗️  Building vector store...")
    
    try:
        from data_processor import get_data_processor
        from vector_store_manager import VectorStoreManager
        
        # Process data - using get_data_processor which loads datasets automatically
        processor = get_data_processor()
        career_data = processor.get_all_careers()
        
        # Save processed data
        processor.save_processed_data()
        
        print(f"✅ Processed {len(career_data)} career entries")
        
        # Build vector store using VectorStoreManager
        vector_manager = VectorStoreManager()
        vector_manager.build_from_datasets(force_rebuild=True)
        
        print("✅ Vector store built successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error building vector store: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function"""
    # Setup
    if not setup_environment():
        sys.exit(1)
    
    # Check if vector store exists
    vector_store_path = Path("vector_store/career_vector_store.index")
    vector_store_data_path = Path("vector_store/career_vector_store.data")
    
    if not vector_store_path.exists() or not vector_store_data_path.exists():
        print("\n📦 Vector store not found. Building now...")
        if not build_vector_store():
            sys.exit(1)
    else:
        print("✅ Vector store already exists.")
    
    # Launch Streamlit app
    print("\n🌐 Launching Career Recommendation System...")
    print("👉 Open your browser to http://localhost:8501")
    print("👋 Press Ctrl+C to stop the server\n")
    
    # Run Streamlit
    import subprocess
    subprocess.run(["streamlit", "run", "src/app.py"])

if __name__ == "__main__":
    main()