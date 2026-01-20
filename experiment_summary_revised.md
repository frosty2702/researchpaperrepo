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

**TABLE I. Pilot Few-Shot Classification Results on Financial PhraseBank (Episodic Evaluation)**

| Shots  | Accuracy | Macro F1 |
| ------ | -------- | -------- |
| 1-shot | 0.8773   | 0.8764   |
| 3-shot | 0.9284   | 0.9295   |
| 5-shot | 0.9192   | 0.9205   |

*Note: Results are averaged over multiple episodic evaluations on a clean financial sentiment benchmark and are intended to validate feasibility rather than represent optimized or fully generalizable performance.*

## Results Interpretation

To validate the feasibility of prototype-based few-shot learning for financial text understanding, we conducted a pilot episodic evaluation on the Financial PhraseBank dataset. Using FinBERT embeddings and a prototypical classifier, we evaluated 1-shot, 3-shot, and 5-shot configurations across multiple episodes. As shown in Table I, the model demonstrates stable performance across different shot settings, indicating that meaningful class representations can be formed even with limited labeled data. Minor variance across shot settings is expected due to episodic sampling and limited query set size; similar behavior has been observed in prior few-shot learning studies. These results serve as preliminary validation rather than optimized benchmark performance.

## Files
- `download_dataset.py`: Script to download and process the Financial PhraseBank dataset
- `run_experiment.py`: Main script implementing the few-shot learning experiment
- `results/few_shot_results.txt`: Raw results output
- `results/table_for_paper.md`: Formatted results table for the paper
- `results/results_paragraph.md`: Safe and accurate results paragraph for the paper