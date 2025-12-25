# Reddit Confessions Topic Modeling with BERTopic

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![BERTopic](https://img.shields.io/badge/BERTopic-0.16+-green.svg)](https://github.com/MaartenGr/BERTopic)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1NOaS836apYGa0avdozC0V7fSTcnoc32u?usp=sharing)
[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/manojbharadwaj/reddit-text-clustering-and-topic-modeling)

An optimized topic modeling pipeline for analyzing Reddit confessions using BERTopic, featuring GPU-accelerated embeddings, parallel processing, and LLM-based topic labeling with multiple approaches.

---

## 📓 Quick Links to Notebooks

| Platform | Link | LLM Approach |
|----------|------|--------------|
| **Google Colab** | [Open in Colab](https://colab.research.google.com/drive/1NOaS836apYGa0avdozC0V7fSTcnoc32u?usp=sharing) | Groq API (GPT-OSS-20B) |
| **Kaggle** | [Open in Kaggle](https://www.kaggle.com/code/manojbharadwaj/reddit-text-clustering-and-topic-modeling) | Local Gemma 2B Model |

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Platform Comparison: Colab vs Kaggle](#platform-comparison-colab-vs-kaggle)
- [Google Colab Setup Guide](#google-colab-setup-guide)
- [Kaggle Setup Guide](#kaggle-setup-guide)
- [Dataset](#dataset)
- [Pipeline Stages](#pipeline-stages)
- [Configuration](#configuration)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## Overview

This project implements an end-to-end topic modeling pipeline to discover and analyze themes within Reddit confessions. The pipeline processes 50,000 posts from the "One Million Reddit Confessions" dataset, automatically identifying topics such as relationship issues, workplace confessions, personal struggles, and more.

### Key Highlights

- **Scalable Processing**: Handles 50,000+ documents efficiently with GPU acceleration
- **Modern NLP Stack**: Combines Sentence Transformers, UMAP, HDBSCAN, and BERTopic
- **Multi-stage Topic Refinement**: Uses KeyBERT, MMR, Flan-T5, and LLMs for progressive topic enhancement
- **Two Platform Options**: Run on Google Colab (with Groq API) or Kaggle (with local LLM)
- **Rich Visualizations**: Interactive plots and exportable visualizations

---

## Architecture

![Architecture Diagram](./assets/RedditTopicModeling.png)

---

## Features

### 🚀 Performance Optimizations
- **GPU-Accelerated Embeddings**: Leverages CUDA for fast sentence encoding
- **Parallel UMAP**: Multi-core CPU utilization with `n_jobs=-1`
- **Parallel HDBSCAN**: Distributed core distance computation
- **Optimized Batch Sizes**: Tuned for T4 GPU memory constraints (batch_size=64)
- **Pre-normalized Embeddings**: Faster cosine similarity calculations

### 📊 Multiple Topic Representations
- **Default c-TF-IDF**: Statistical keyword extraction
- **KeyBERTInspired**: Embedding-based keyword refinement
- **MaximalMarginalRelevance**: Diversified keyword selection (diversity=0.5)
- **Flan-T5**: Local LLM-based topic descriptions
- **GPT/Gemma**: High-quality topic labels in camel case format

### 📈 Rich Visualizations
- Interactive document clusters (Plotly)
- Topic keyword bar charts
- Topic similarity heatmaps
- Hierarchical topic dendrograms
- DataMap plots for publication-quality exports

---

## Platform Comparison: Colab vs Kaggle

Both notebooks produce the same results but differ in how they handle LLM-based topic labeling:

| Feature | Google Colab | Kaggle |
|---------|--------------|--------|
| **Notebook File** | `reddit_text_clustering_and_topic_modeling_colab.ipynb` | `reddit-text-clustering-and-topic-modeling_kaggle.ipynb` |
| **LLM for Topic Labeling** | Groq API (GPT-OSS-20B) | Local Gemma 2B |
| **API Key Required** | ✅ Yes (Groq API Key) | ❌ No |
| **Internet Required for LLM** | ✅ Yes | ❌ No (after model loads) |
| **Rate Limiting** | Yes (8000 req/min) | None |
| **Retry Mechanism** | Exponential backoff | Simple retry |
| **GPU Memory Usage** | Lower (API-based) | Higher (local model) |
| **Secrets Management** | `google.colab.userdata` | `kaggle_secrets.UserSecretsClient` |
| **Best For** | Quick runs, larger models | Offline work, no API costs |

### Which Should You Choose?

- **Choose Google Colab if:**
  - You have a Groq API key
  - You want access to larger models (GPT-OSS-20B or 120B)
  - You prefer faster execution (API calls vs local inference)
  - You're okay with rate limits and potential API costs

- **Choose Kaggle if:**
  - You don't want to manage API keys
  - You prefer completely free execution
  - You want reproducible results without external dependencies
  - You're okay with smaller local models (Gemma 2B)

---

## Google Colab Setup Guide

### Prerequisites
- Google account
- Groq API key ([Get one free at console.groq.com](https://console.groq.com))

### Step-by-Step Instructions

#### Step 1: Open the Notebook
Click the badge below or use the direct link:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1NOaS836apYGa0avdozC0V7fSTcnoc32u?usp=sharing)

#### Step 2: Enable GPU Runtime
1. Go to **Runtime** → **Change runtime type**
2. Select **T4 GPU** under Hardware accelerator
3. Click **Save**

#### Step 3: Add Your Groq API Key
1. Click the **🔑 (Key icon)** in the left sidebar
2. Click **"+ Add new secret"**
3. Set the name as: `GROQ_API_KEY`
4. Paste your Groq API key as the value
5. Toggle the **"Notebook access"** switch to ON

#### Step 4: Run the Notebook
- Run all cells sequentially: **Runtime** → **Run all**
- Or run cells individually with `Shift + Enter`

### Key Code Differences (Colab)

**Secrets Access:**
```python
from google.colab import userdata

client = openai.OpenAI(
    api_key=userdata.get('GROQ_API_KEY'),
    base_url="https://api.groq.com/openai/v1",
)
```

**LLM Topic Labeling (with retry mechanism):**
```python
topic_model = update_topics_with_retry(
    topic_model,
    confessions,
    client,
    GPT_PROMPT,
    model="openai/gpt-oss-20b",
    max_retries=CONFIG['api_max_retries'],
    base_delay=CONFIG['api_base_delay'],
    batch_size=CONFIG['api_batch_size'],
    inter_batch_delay=CONFIG['api_inter_batch_delay']
)
```

### Colab-Specific Features
- **Exponential Backoff**: Handles Groq's 8000 requests/minute limit
- **Batch Processing**: Groups API calls with delays
- **Jitter**: Randomized delays to prevent synchronized retries
- **Empty Response Detection**: Automatically retries failed requests

---

## Kaggle Setup Guide

### Prerequisites
- Kaggle account
- No API keys required!

### Step-by-Step Instructions

#### Step 1: Open the Notebook
Click the badge below or use the direct link:

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/manojbharadwaj/reddit-text-clustering-and-topic-modeling)

#### Step 2: Copy and Edit the Notebook
1. Click **"Copy & Edit"** button (top right)
2. This creates your own copy that you can run and modify

#### Step 3: Enable GPU
1. On the right sidebar, find **"Settings"**
2. Under **"Accelerator"**, select **GPU T4 x2** or **GPU P100**
3. Enable **Internet** (required for downloading the dataset)

#### Step 4: Add the Gemma Model (Already Added)
The notebook already has Gemma 2B model attached. If you need to add it manually:
1. Click **"+ Add Input"** on the right sidebar
2. Go to **"Models"** tab
3. Search for **"gemma"**
4. Select **"Gemma / Transformers / 2b-it"**
5. Click **"Add"**

#### Step 5: Run the Notebook
- Click **"Run All"** at the top
- Or run cells individually with `Shift + Enter`

### Key Code Differences (Kaggle)

**Model Loading (Local):**
```python
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

MODEL_PATH = "/kaggle/input/gemma/transformers/2b-it/3/"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto"
)
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
```

**LLM Topic Labeling (Local Model):**
```python
topic_model = update_topics_with_local_llm(
    topic_model,
    confessions,
    generator,
    GPT_PROMPT,
    max_retries=3,
    use_keras_hub=False
)
```

### Kaggle-Specific Features
- **No Rate Limits**: Local model inference
- **No API Costs**: Completely free
- **Simpler Retry Logic**: Only needed for occasional failures
- **Model Options**: Can swap Gemma 2B for other models (Llama, Mistral)

### Optional: Using Groq API in Kaggle
If you prefer using Groq API in Kaggle (commented out in notebook):

1. Go to **Add-ons** → **Secrets**
2. Add a secret named `GROQ_API_KEY`
3. Uncomment the Groq API cells in the notebook

```python
from kaggle_secrets import UserSecretsClient

user_secrets = UserSecretsClient()
client = openai.OpenAI(
    api_key=user_secrets.get_secret('GROQ_API_KEY'),
    base_url="https://api.groq.com/openai/v1",
)
```

---

## Dataset

### Source
**SocialGrep One Million Reddit Confessions**
- Platform: Hugging Face Datasets
- URL: `SocialGrep/one-million-reddit-confessions`
- Total Size: 1,000,000 Reddit posts

### Preprocessing
The pipeline filters out invalid entries:
- Posts marked as `[removed]`
- Posts marked as `[deleted]`
- Empty posts (`""` or whitespace only)
- Posts with `None` as selftext

### Sample Size
- **Default**: 50,000 posts (configurable via `CONFIG['num_samples']`)

### Data Fields Used
| Field | Description |
|-------|-------------|
| `title` | Post title (used for visualization labels) |
| `selftext` | Post content (primary text for topic modeling) |

---

## Pipeline Stages

### 1. Data Ingestion & Preprocessing
```python
from datasets import load_dataset

dataset_full = load_dataset("SocialGrep/one-million-reddit-confessions")["train"]
filtered_dataset = dataset_full.filter(is_valid_entry, num_proc=4)
dataset = filtered_dataset.select(range(50000))
```

### 2. Text Embedding
```python
embedding_model = SentenceTransformer('thenlper/gte-small', device='cuda')
embeddings = embedding_model.encode(confessions, batch_size=64, normalize_embeddings=True)
```
- **Model**: `thenlper/gte-small` (384 dimensions)
- **Optimization**: Pre-normalized for cosine similarity

### 3. Dimensionality Reduction (UMAP)
```python
umap_model = UMAP(n_components=32, min_dist=0.0, metric='cosine', n_jobs=-1)
```
- **32 dimensions** for clustering
- **2 dimensions** for visualization

### 4. Clustering (HDBSCAN)
```python
hdbscan_model = HDBSCAN(min_cluster_size=75, metric='euclidean', core_dist_n_jobs=-1)
```

### 5. Topic Modeling (BERTopic)
```python
topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    calculate_probabilities=False
).fit(confessions, embeddings)
```

### 6. Topic Enhancement (Progressive Refinement)

| Stage | Method | Purpose |
|-------|--------|---------|
| 1 | KeyBERTInspired | Embedding-based keyword refinement |
| 2 | MaximalMarginalRelevance | Diversify keywords (diversity=0.5) |
| 3 | Flan-T5 | Generate topic descriptions |
| 4 | GPT/Gemma | Generate camel case topic labels |

### 7. Visualization
- Interactive document maps (Plotly)
- Topic bar charts
- Similarity heatmaps
- DataMap plots (PNG export)

---

## Configuration

All parameters are centralized for easy tuning:

```python
CONFIG = {
    # Data settings
    'num_samples': 50000,
    
    # Embedding settings
    'embedding_model_name': 'thenlper/gte-small',
    'embedding_batch_size': 64,
    
    # UMAP settings
    'umap_n_components': 32,
    'umap_n_components_viz': 2,
    'umap_min_dist': 0.0,
    'umap_metric': 'cosine',
    'umap_n_jobs': -1,
    'umap_random_state': 42,
    
    # HDBSCAN settings
    'hdbscan_min_cluster_size': 75,
    'hdbscan_metric': 'euclidean',
    'hdbscan_cluster_selection_method': 'eom',
    'hdbscan_core_dist_n_jobs': -1,
    
    # API settings (Colab only)
    'api_max_retries': 5,
    'api_base_delay': 1.0,
    'api_batch_size': 10,
    'api_inter_batch_delay': 2.0,
}
```

---

## Results

### Sample Topics Discovered

| Topic ID | LLM Label | Top Keywords |
|----------|-----------|--------------|
| 0 | Relationship Guilt | cheated, affair, husband, wife |
| 1 | Workplace Confessions | boss, job, coworker, fired |
| 2 | Family Secrets | parents, mother, father, family |
| 3 | Addiction Struggles | drugs, alcohol, addiction, sober |
| 4 | Academic Dishonesty | cheating, exam, school, grades |

### Topic Distribution
- **Total Documents**: 50,000
- **Number of Topics**: ~27 (varies by run)
- **Outliers**: ~16% of documents

---

## Troubleshooting

### Common Issues

#### Google Colab Issues

**1. Groq API Rate Limit Errors**
```
openai.RateLimitError: Rate limit exceeded
```
**Solution**: The retry mechanism handles this automatically. If persistent, increase delays:
```python
CONFIG['api_base_delay'] = 2.0
CONFIG['api_inter_batch_delay'] = 5.0
```

**2. API Key Not Found**
```
KeyError: 'GROQ_API_KEY'
```
**Solution**: Add your API key to Colab secrets (see [Step 3](#step-3-add-your-groq-api-key))

#### Kaggle Issues

**1. CUDA Out of Memory**
```
OutOfMemoryError: CUDA out of memory
```
**Solution**: The Gemma 2B model is already optimized. If still failing:
- Use `torch_dtype=torch.float16`
- Reduce `CONFIG['embedding_batch_size']` to 32
- Clear GPU memory before loading LLM:
```python
import gc
import torch
gc.collect()
torch.cuda.empty_cache()
```

**2. Model Not Found**
```
Model NOT found at /kaggle/input/gemma/...
```
**Solution**: Add the Gemma model to your notebook (see [Step 4](#step-4-add-the-gemma-model-already-added))

#### Common to Both Platforms

**3. Dataset Loading Fails**
```
ConnectionError: Unable to reach HuggingFace
```
**Solution**: Check internet connection. In Kaggle, ensure Internet is enabled.

**4. UMAP Memory Error**
```
MemoryError during UMAP fit
```
**Solution**: Enable low memory mode:
```python
UMAP(low_memory=True)
```

---

## File Structure

```
├── README.md
├── reddit_text_clustering_and_topic_modeling_colab.ipynb  # Google Colab version
├── reddit-text-clustering-and-topic-modeling_kaggle.ipynb # Kaggle version
├── reddit-text-clustering-and-topic-modeling.html # html file to read
├── assets/
│   └── RedditTopicModeling.png  # architecture diagram
│   └── groq.png # snapshot of API calls to Groq
└── outputs/
    └── datamapplot_kaggle.png
    └── datamapplot_colab.png
```

---

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments
- **[GenAI Bootcamp](https://flyvidesh.online/gen-ai-professional-bootcamp)** Vizuara
- **[BERTopic](https://github.com/MaartenGr/BERTopic)** by Maarten Grootendorst - Core topic modeling framework
- **[SocialGrep](https://socialgrep.com/)** - Reddit confessions dataset
- **[Sentence Transformers](https://www.sbert.net/)** - Text embedding models
- **[Groq](https://groq.com/)** - Fast LLM inference API
- **[Google Gemma](https://ai.google.dev/gemma)** - Open-source LLM
- **[UMAP](https://umap-learn.readthedocs.io/)** - Dimensionality reduction
- **[HDBSCAN](https://hdbscan.readthedocs.io/)** - Density-based clustering

---

<p align="center">
  Made with ❤️ for the NLP community
</p>

<p align="center">
  <a href="#reddit-confessions-topic-modeling-with-bertopic">Back to Top</a>
</p>
