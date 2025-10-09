#!/usr/bin/env python3
"""
Create task index from existing generated task directories.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List

def create_task_index():
    """Create task index from existing generated task directories."""
    generated_dir = Path("generated")
    
    if not generated_dir.exists():
        print(f"Generated directory not found: {generated_dir}")
        return
    
    index = {
        'generated_tasks': [],
        'total_tasks': 0,
        'generation_timestamp': str(Path().cwd())
    }
    
    # Scan all task directories
    for task_dir in generated_dir.iterdir():
        if task_dir.is_dir():
            metadata_file = task_dir / 'metadata.json'
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                        
                    # Add to index
                    index['generated_tasks'].append({
                        'variant_id': metadata['variant_id'],
                        'task_id': metadata['task_id'],
                        'type': metadata['type'],
                        'cognitive_load': metadata['cognitive_load'],
                        'emotional_intensity': metadata['emotional_intensity'],
                        'path': str(task_dir)
                    })
                    index['total_tasks'] += 1
                    print(f"Added task: {metadata['variant_id']}")
                    
                except Exception as e:
                    print(f"Error processing {task_dir}: {e}")
    
    # Save index
    index_file = generated_dir / 'task_index.json'
    with open(index_file, 'w') as f:
        json.dump(index, f, indent=2)
    
    print(f"\n✅ Created task index with {index['total_tasks']} tasks")
    print(f"Index saved to: {index_file}")

if __name__ == '__main__':
    create_task_index() 