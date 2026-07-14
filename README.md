<div align="center">
   <h1>EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement</h1>
   <div>
      <!-- <a href="https://arxiv.org/abs/2605.07457"><img src="https://arxiv.org/abs/2605.07457"/></a> -->
      <a href="https://arxiv.org/abs/2605.07457"><img src="https://img.shields.io/badge/Arxiv-2605.07457-red"/></a>
   </div>
</div>

📦 Installation

```bash
pip install 'ms-swift' -U
pip install diffusers==0.37.1 transformers==5.3.0
```

📥 Model Weights

You can download the model weights from the following link:
[EditRefiner](https://huggingface.co/TmpAccount/EditRefiner/tree/main)


⚡ Quick Start

```bash
python inference_main.py \
  --source_image "/path/to/source.jpg" \
  --edited_image "/path/to/edited.jpg" \
  --instruction "xxx" \
  --output_dir "./output" \
  --max_iters 4
```
