"""
BART-based text summarization for book descriptions
"""
import sqlite3
import logging
import re

logger = logging.getLogger(__name__)

class TextSummarizer:
    def __init__(self, db_path="books_recommender.db"):
        self.db_path = db_path
        self.summarizer = None
        self.init_bart_model()
        self.init_summary_table()
        
    def init_bart_model(self):
        """Initialize BART model for summarization"""
        try:
            # Try to import and load BART-large-cnn model
            from transformers import pipeline
            
            self.summarizer = pipeline(
                "summarization", 
                model="facebook/bart-large-cnn",
                device=-1  # Use CPU
            )
            logger.info("✅ BART-large-cnn model loaded successfully")
            
        except ImportError:
            logger.warning("⚠️ Transformers not available, using fallback summarization")
            self.summarizer = None
        except Exception as e:
            logger.warning(f"⚠️ Error loading BART model: {e}")
            self.summarizer = None
        
    def init_summary_table(self):
        """Initialize the summary storage table"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS book_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    book_id TEXT UNIQUE,
                    original_description TEXT,
                    summary TEXT,
                    model_used TEXT DEFAULT 'bart-large-cnn',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("✅ Summary table initialized")
        except Exception as e:
            logger.error(f"❌ Error initializing summary table: {e}")
    
    def clean_text(self, text):
        """Clean and prepare text for BART processing"""
        if not text or not isinstance(text, str):
            return ""
        
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text.strip())
        # Keep most punctuation for BART
        text = re.sub(r'[^\w\s.,!?;:\'-]', '', text)
        return text
    
    def fallback_summary(self, text):
        """Simple fallback summarization if BART fails"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip() and len(s) > 20]
        
        if len(sentences) <= 2:
            return text
        
        # Take first and last sentence, plus one middle
        summary_parts = [sentences[0]]
        if len(sentences) > 2:
            mid_idx = len(sentences) // 2
            summary_parts.append(sentences[mid_idx])
        if len(sentences) > 1:
            summary_parts.append(sentences[-1])
        
        return '. '.join(summary_parts) + '.'
    
    def create_summary(self, text):
        """Create a summary using BART or fallback method"""
        if not text or len(text.strip()) < 100:
            return text  # Return original if too short
        
        cleaned_text = self.clean_text(text)
        
        # Try BART summarization first
        if self.summarizer:
            try:
                # BART works best with 100-1024 tokens
                if len(cleaned_text) > 1000:
                    cleaned_text = cleaned_text[:1000]
                
                result = self.summarizer(
                    cleaned_text, 
                    max_length=130, 
                    min_length=30, 
                    do_sample=False
                )
                
                summary = result[0]['summary_text']
                logger.info("✅ BART summary created successfully")
                return summary
                
            except Exception as e:
                logger.warning(f"⚠️ BART summarization failed: {e}")
        
        # Fallback to simple summarization
        return self.fallback_summary(cleaned_text)
    
    def get_or_create_summary(self, book_id, description):
        """Get existing summary or create new one"""
        try:
            # Check if summary already exists
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT summary FROM book_summaries 
                WHERE book_id = ?
            ''', (str(book_id),))
            
            result = cursor.fetchone()
            
            if result:
                conn.close()
                return result[0]
            
            # Create new summary
            summary = self.create_summary(description)
            
            # Store summary
            cursor.execute('''
                INSERT OR REPLACE INTO book_summaries 
                (book_id, original_description, summary) 
                VALUES (?, ?, ?)
            ''', (str(book_id), description, summary))
            
            conn.commit()
            conn.close()
            
            logger.info(f"✅ Created summary for book {book_id}")
            return summary
            
        except Exception as e:
            logger.error(f"❌ Error creating summary: {e}")
            return description  # Return original on error
    
    def clear_summaries(self):
        """Clear all stored summaries (for testing)"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM book_summaries')
            conn.commit()
            conn.close()
            logger.info("✅ Cleared all summaries")
        except Exception as e:
            logger.error(f"❌ Error clearing summaries: {e}")

# Global summarizer instance
summarizer = TextSummarizer()