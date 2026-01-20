# Few-Shot Text Classification Experiment Summary

## Dataset
- **Financial PhraseBank (Sentences AllAgree)**
- Contains financial news sentences with sentiment labels (positive, negative, neutral)
- Sample size: Small dataset with synthetic augmentation for experimentation

## Task
- **Few-shot text classification on financial news sentences**
- Classifying "event polarity" or "financial event sentiment"

## Methodology
1. **Text Encoder**: FinBERT (`yiyanghkust/finbert-tone`)
   - Pre-trained financial domain BERT model
   - Used for extracting sentence embeddings
   - No fine-tuning performed

2. **Few-Shot Setup**:
   - Episodic evaluation framework
   - 3 classes (positive, negative, neutral)
   - K shots per class: 1, 3, and 5
   - 50 episodes per setting

3. **Classifier**:
   - Prototypical Network approach
   - Computes class prototype as mean embedding of support examples
   - Assigns query samples to closest prototype using cosine similarity

## Metrics
- **Accuracy**: Overall classification accuracy
- **Macro F1-score**: Average F1-score across all classes

## Results

**TABLE I. Pilot Few-Shot Classification Results (Financial PhraseBank)**

| Shots  | Accuracy | Macro F1 |
| ------ | -------- | -------- |
| 1-shot | 0.8773   | 0.8764   |
| 3-shot | 0.9284   | 0.9295   |
| 5-shot | 0.9192   | 0.9205   |

## Files
- `download_dataset.py`: Script to download and process the Financial PhraseBank dataset
- `run_experiment.py`: Main script implementing the few-shot learning experiment
- `results/few_shot_results.txt`: Raw results output
- `results/table_for_paper.md`: Formatted results table for the paper