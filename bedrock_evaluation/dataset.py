"""Dataset handling utilities for MEDEC dataset."""

import os
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MEDECExample:
    """Single example from MEDEC dataset."""
    
    text_id: str
    text: str
    sentences: str
    error_flag: int
    error_type: Optional[str]
    error_sentence_id: Optional[int]
    error_sentence: Optional[str]
    corrected_sentence: Optional[str]
    corrected_text: Optional[str]
    
    def has_error(self) -> bool:
        """Check if this example contains an error."""
        return self.error_flag == 1
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "text_id": self.text_id,
            "text": self.text,
            "sentences": self.sentences,
            "error_flag": self.error_flag,
            "error_type": self.error_type,
            "error_sentence_id": self.error_sentence_id,
            "error_sentence": self.error_sentence,
            "corrected_sentence": self.corrected_sentence,
            "corrected_text": self.corrected_text,
        }


class MEDECDataset:
    """Handler for MEDEC dataset."""
    
    def __init__(self, dataset_path: str = "/projects/sandbox/MEDEC/MEDEC-MS"):
        """Initialize MEDEC dataset handler.
        
        Args:
            dataset_path: Path to MEDEC-MS directory
        """
        self.dataset_path = dataset_path
        self.train_path = os.path.join(
            dataset_path, "MEDEC-Full-TrainingSet-with-ErrorType.csv"
        )
        self.val_path = os.path.join(
            dataset_path, "MEDEC-MS-ValidationSet-with-GroundTruth-and-ErrorType.csv"
        )
        self.test_path = os.path.join(
            dataset_path, "MEDEC-MS-TestSet-with-GroundTruth-and-ErrorType.csv"
        )
        
        # Verify files exist
        self._verify_files()
    
    def _verify_files(self):
        """Verify that dataset files exist."""
        for path, name in [
            (self.train_path, "Training set"),
            (self.val_path, "Validation set"),
            (self.test_path, "Test set"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} not found at {path}")
    
    def load_split(self, split: str = "test") -> List[MEDECExample]:
        """Load a dataset split.
        
        Args:
            split: One of 'train', 'val', or 'test'
            
        Returns:
            List of MEDECExample objects
        """
        if split == "train":
            path = self.train_path
        elif split == "val" or split == "validation":
            path = self.val_path
        elif split == "test":
            path = self.test_path
        else:
            raise ValueError(f"Unknown split: {split}. Use 'train', 'val', or 'test'.")
        
        df = pd.read_csv(path)
        examples = []
        
        for _, row in df.iterrows():
            example = MEDECExample(
                text_id=str(row["Text ID"]),
                text=str(row["Text"]),
                sentences=str(row["Sentences"]),
                error_flag=int(row["Error Flag"]),
                error_type=str(row["Error Type"]) if pd.notna(row["Error Type"]) else None,
                error_sentence_id=(
                    int(row["Error Sentence ID"])
                    if pd.notna(row["Error Sentence ID"])
                    else None
                ),
                error_sentence=(
                    str(row["Error Sentence"])
                    if pd.notna(row["Error Sentence"])
                    else None
                ),
                corrected_sentence=(
                    str(row["Corrected Sentence"])
                    if pd.notna(row["Corrected Sentence"])
                    else None
                ),
                corrected_text=(
                    str(row["Corrected Text"])
                    if pd.notna(row["Corrected Text"])
                    else None
                ),
            )
            examples.append(example)
        
        return examples
    
    def load_dataframe(self, split: str = "test") -> pd.DataFrame:
        """Load a dataset split as pandas DataFrame.
        
        Args:
            split: One of 'train', 'val', or 'test'
            
        Returns:
            Pandas DataFrame
        """
        if split == "train":
            path = self.train_path
        elif split == "val" or split == "validation":
            path = self.val_path
        elif split == "test":
            path = self.test_path
        else:
            raise ValueError(f"Unknown split: {split}. Use 'train', 'val', or 'test'.")
        
        return pd.read_csv(path)
    
    def get_statistics(self, split: str = "test") -> Dict:
        """Get statistics for a dataset split.
        
        Args:
            split: One of 'train', 'val', or 'test'
            
        Returns:
            Dictionary with statistics
        """
        examples = self.load_split(split)
        
        total = len(examples)
        with_errors = sum(1 for ex in examples if ex.has_error())
        without_errors = total - with_errors
        
        # Count by error type
        error_types = {}
        for ex in examples:
            if ex.has_error() and ex.error_type:
                error_types[ex.error_type] = error_types.get(ex.error_type, 0) + 1
        
        return {
            "total_examples": total,
            "examples_with_errors": with_errors,
            "examples_without_errors": without_errors,
            "error_percentage": (with_errors / total * 100) if total > 0 else 0,
            "error_types": error_types,
        }
    
    def sample_examples(
        self,
        split: str = "test",
        n: int = 10,
        with_errors_only: bool = False,
        error_type: Optional[str] = None,
    ) -> List[MEDECExample]:
        """Sample examples from a split.
        
        Args:
            split: One of 'train', 'val', or 'test'
            n: Number of examples to sample
            with_errors_only: If True, only sample examples with errors
            error_type: If specified, only sample examples with this error type
            
        Returns:
            List of sampled MEDECExample objects
        """
        examples = self.load_split(split)
        
        # Filter examples
        if with_errors_only:
            examples = [ex for ex in examples if ex.has_error()]
        
        if error_type:
            examples = [
                ex for ex in examples
                if ex.has_error() and ex.error_type == error_type
            ]
        
        # Sample
        import random
        n = min(n, len(examples))
        return random.sample(examples, n)


def create_prompt_for_task(example: MEDECExample, task: str = "all") -> str:
    """Create a prompt for a specific MEDEC task.
    
    Args:
        example: MEDEC example
        task: One of 'detection', 'extraction', 'correction', or 'all'
        
    Returns:
        Formatted prompt string
    """
    text = example.text
    
    if task == "detection":
        prompt = f"""Please analyze the following clinical text and determine if it contains a medical error.

Clinical Text:
{text}

Task: Does this clinical text contain a medical error? Answer with 1 (contains error) or 0 (no error).

Your answer (0 or 1):"""
        
    elif task == "extraction":
        prompt = f"""Please analyze the following clinical text and extract the sentence that contains a medical error.

Clinical Text:
{text}

Task: If this text contains a medical error, please identify and extract the exact sentence that contains the error. If there is no error, respond with "No error found."

Error sentence:"""
        
    elif task == "correction":
        prompt = f"""Please analyze the following clinical text, identify any medical error, and provide a corrected version.

Clinical Text:
{text}

Task: 
1. Determine if the text contains a medical error
2. If yes, identify the sentence with the error
3. Provide a corrected version of that sentence

Please structure your response as:
- Error Present: (Yes/No)
- Error Sentence: (the sentence with error, or "N/A" if no error)
- Corrected Sentence: (the corrected sentence, or "N/A" if no error)

Your response:"""
        
    else:  # task == "all"
        prompt = f"""Please analyze the following clinical text for medical errors and provide a complete analysis.

Clinical Text:
{text}

Task:
1. Determine if the text contains a medical error (error flag: 0 or 1)
2. If an error exists, identify the type of error (e.g., Diagnosis, Management, Treatment, Pharmacotherapy, Causal Organism)
3. Extract the sentence containing the error
4. Provide a corrected version of that sentence
5. Provide the fully corrected clinical text

Please structure your response as:
- Error Flag: (0 or 1)
- Error Type: (type of error, or "N/A" if no error)
- Error Sentence: (the sentence with error, or "N/A" if no error)
- Corrected Sentence: (the corrected sentence, or "N/A" if no error)
- Corrected Full Text: (complete corrected text, or "N/A" if no error)

Your response:"""
    
    return prompt


def get_system_prompt() -> str:
    """Get the system prompt for MEDEC evaluation.
    
    Returns:
        System prompt string
    """
    return """You are a medical expert AI assistant specializing in detecting and correcting medical errors in clinical notes. Your task is to carefully analyze clinical texts for potential errors in diagnosis, management, treatment, pharmacotherapy, or causal organism identification.

When analyzing clinical texts:
1. Apply your medical knowledge to identify factual errors
2. Consider the clinical context and patient presentation
3. Be precise in identifying the exact location of errors
4. Provide accurate corrections based on medical best practices
5. If no error is present, clearly state so

Provide clear, structured responses following the requested format."""
