# Optimized LLM Deployment with 4-Bit Quantization for Scalable Text Generation

An efficient **text generation pipeline** using **Hugging Face Transformers** and **Google’s Gemma-2B** model with **4-bit quantization** for reduced memory footprint and scalable deployment.  

---

## Tech Stack
- **Hugging Face Transformers** – Model & inference pipeline  
- **BitsAndBytes (4-bit Quantization)** – Memory-efficient deployment  
- **Gemma-2B** – LLM backbone  
- **PyTorch** – Deep learning framework  
- **AutoTokenizer** – Efficient text preprocessing  
- **Model Parallelism** – Multi-device execution  

---

## Summary
- Built a **scalable text generation system** with Hugging Face & Gemma-2B.  
- Applied **4-bit quantization via BitsAndBytes** to reduce GPU memory usage.  
- Leveraged `device_map="auto"` for **hardware-aware inference**.  
- Optimized **tokenization and inference** for improved throughput.  
- Established a foundation for **dataset-based fine-tuning** and production-scale deployment.