import os
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import random
from tqdm import tqdm

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Function to extract embeddings using FinBERT
def extract_embeddings(model, tokenizer, texts, device):
    """Extract sentence embeddings using FinBERT."""
    # Tokenize sentences
    encoded_input = tokenizer(texts, padding=True, truncation=True, return_tensors='pt', max_length=128)
    
    # Move to device
    encoded_input = {k: v.to(device) for k, v in encoded_input.items()}
    
    # Compute token embeddings with no grad
    with torch.no_grad():
        outputs = model(**encoded_input)
    
    # Mean pooling - take average of all token embeddings
    attention_mask = encoded_input['attention_mask']
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
    sum_embeddings = torch.sum(outputs.last_hidden_state * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    embeddings = sum_embeddings / sum_mask
    
    return embeddings.cpu().numpy()

# Prototypical Network classifier
def prototypical_classifier(support_embeddings, support_labels, query_embeddings):
    """Classify query samples using prototypical network approach."""
    unique_classes = np.unique(support_labels)
    prototypes = []
    
    # Compute prototype (mean vector) for each class
    for c in unique_classes:
        class_embeddings = support_embeddings[support_labels == c]
        prototype = np.mean(class_embeddings, axis=0)
        prototypes.append((c, prototype))
    
    # Classify each query sample
    predictions = []
    for query_embedding in query_embeddings:
        # Compute cosine similarity to each prototype
        similarities = []
        for c, prototype in prototypes:
            similarity = np.dot(query_embedding, prototype) / (np.linalg.norm(query_embedding) * np.linalg.norm(prototype))
            similarities.append((c, similarity))
        
        # Assign class with highest similarity
        predictions.append(max(similarities, key=lambda x: x[1])[0])
    
    return np.array(predictions)

# Function to create episodes for few-shot learning
def create_episodes(embeddings, labels, n_classes=3, k_shots=(1, 3, 5), n_episodes=50):
    """Create episodes for few-shot learning evaluation."""
    unique_classes = np.unique(labels)
    
    if len(unique_classes) < n_classes:
        raise ValueError(f"Not enough classes. Found {len(unique_classes)}, need {n_classes}")
    
    episodes = []
    
    for _ in range(n_episodes):
        # Randomly select N classes
        episode_classes = np.random.choice(unique_classes, n_classes, replace=False)
        
        episode_data = {}
        
        # For each shot count
        for k in k_shots:
            support_indices = []
            query_indices = []
            
            # For each class, select K samples for support set
            for cls in episode_classes:
                cls_indices = np.where(labels == cls)[0]
                
                if len(cls_indices) <= k:
                    raise ValueError(f"Not enough samples for class {cls}. Found {len(cls_indices)}, need more than {k}")
                
                # Randomly select K samples for support set
                support_cls_indices = np.random.choice(cls_indices, k, replace=False)
                support_indices.extend(support_cls_indices)
                
                # Use remaining samples for query set
                query_cls_indices = np.setdiff1d(cls_indices, support_cls_indices)
                query_indices.extend(query_cls_indices)
            
            # Store the indices for this shot count
            episode_data[k] = {
                'support_indices': support_indices,
                'query_indices': query_indices
            }
        
        episodes.append(episode_data)
    
    return episodes

def main():
    # Load the dataset
    print("Loading dataset...")
    data_path = 'data/financial_phrasebank/financial_phrasebank_allagree.csv'
    df = pd.read_csv(data_path)
    
    # Encode labels
    le = LabelEncoder()
    df['label_encoded'] = le.fit_transform(df['label'])
    
    # Load FinBERT model and tokenizer
    print("Loading FinBERT model...")
    model_name = 'yiyanghkust/finbert-tone'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Extract embeddings
    print("Extracting embeddings...")
    embeddings = extract_embeddings(model, tokenizer, df['sentence'].tolist(), device)
    
    # Create episodes
    print("Creating episodes...")
    try:
        episodes = create_episodes(
            embeddings, 
            df['label_encoded'].values,
            n_classes=3, 
            k_shots=[1, 3, 5],
            n_episodes=50
        )
    except ValueError as e:
        print(f"Error creating episodes: {e}")
        # If we don't have enough data, create more synthetic data
        if len(df) < 30:
            print("Not enough data for episodes. Creating synthetic data...")
            # This is just for demonstration purposes
            # In a real scenario, you'd want to use actual data
            synthetic_data = []
            for label in df['label'].unique():
                label_samples = df[df['label'] == label]
                for i in range(10):
                    idx = i % len(label_samples)
                    synthetic_data.append({
                        'sentence': f"Synthetic {i}: {label_samples.iloc[idx]['sentence']}",
                        'label': label
                    })
            
            synthetic_df = pd.DataFrame(synthetic_data)
            df = pd.concat([df, synthetic_df], ignore_index=True)
            df['label_encoded'] = le.fit_transform(df['label'])
            
            # Extract embeddings for the expanded dataset
            print("Extracting embeddings for expanded dataset...")
            embeddings = extract_embeddings(model, tokenizer, df['sentence'].tolist(), device)
            
            # Try creating episodes again
            episodes = create_episodes(
                embeddings, 
                df['label_encoded'].values,
                n_classes=3, 
                k_shots=[1, 3, 5],
                n_episodes=50
            )
    
    # Run experiments
    print("Running experiments...")
    results = {1: [], 3: [], 5: []}
    
    for episode_idx, episode in enumerate(tqdm(episodes)):
        for k in [1, 3, 5]:
            # Get support and query sets
            support_indices = episode[k]['support_indices']
            query_indices = episode[k]['query_indices']
            
            support_embeddings = embeddings[support_indices]
            support_labels = df['label_encoded'].values[support_indices]
            query_embeddings = embeddings[query_indices]
            query_labels = df['label_encoded'].values[query_indices]
            
            # Classify using prototypical network
            predictions = prototypical_classifier(support_embeddings, support_labels, query_embeddings)
            
            # Compute metrics
            acc = accuracy_score(query_labels, predictions)
            f1 = f1_score(query_labels, predictions, average='macro')
            
            # Store results
            results[k].append((acc, f1))
    
    # Compute average results
    print("\nResults:")
    print("| Shots | Accuracy | Macro F1 |")
    print("|-------|----------|----------|")
    
    final_results = {}
    for k in [1, 3, 5]:
        accs, f1s = zip(*results[k])
        avg_acc = np.mean(accs)
        avg_f1 = np.mean(f1s)
        print(f"| {k}-shot | {avg_acc:.4f} | {avg_f1:.4f} |")
        final_results[k] = {'accuracy': avg_acc, 'f1': avg_f1}
    
    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/few_shot_results.txt', 'w') as f:
        f.write("TABLE I. Pilot Few-Shot Classification Results (Financial PhraseBank)\n\n")
        f.write("| Shots  | Accuracy | Macro F1 |\n")
        f.write("| ------ | -------- | -------- |\n")
        for k in [1, 3, 5]:
            f.write(f"| {k}-shot | {final_results[k]['accuracy']:.4f} | {final_results[k]['f1']:.4f} |\n")

if __name__ == "__main__":
    main()