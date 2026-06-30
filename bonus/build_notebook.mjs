// Emits vedaz_lora_finetune.ipynb (valid nbformat 4 JSON).
// Run: node build_notebook.mjs
import { writeFile } from "fs/promises";

const md = (src) => ({ cell_type: "markdown", metadata: {}, source: src });
const code = (src) => ({ cell_type: "code", metadata: {}, execution_count: null, outputs: [], source: src });

// Each source is an array of lines (notebook convention).
const cells = [
  md([
    "# Vedaz — LoRA fine-tune (bonus)\n",
    "\n",
    "LoRA-fine-tunes a small open model on the 15 example chats, then shows a before/after generation.\n",
    "\n",
    "**Run on Google Colab with a GPU:** Runtime -> Change runtime type -> T4 GPU.\n",
    "Upload `vedaz_astrologer_finetune.jsonl` to the Colab file panel first.\n",
    "\n",
    "15 examples is tiny, so this demonstrates the workflow and the voice shift, not a production model. Feed it the filtered output of `generator.py` for a real run.",
  ]),
  code([
    "# Pinned for reproducibility. trl 0.12 moved dataset_text_field/max_seq_length\n",
    "# out of SFTTrainer into SFTConfig, AND requires transformers>=4.46 (it passes\n",
    "# processing_class to the HF Trainer, which only exists in 4.46+). Keep them aligned.\n",
    "!pip -q install \"transformers>=4.46,<4.47\" \"trl==0.12.*\" \"peft>=0.13\" \"datasets>=2.20\" accelerate bitsandbytes",
  ]),
  md(["## 1. Load and format the data"]),
  code([
    "import json\n",
    "from datasets import Dataset\n",
    "\n",
    "rows = [json.loads(l) for l in open('vedaz_astrologer_finetune.jsonl', encoding='utf-8') if l.strip()]\n",
    "print(f'{len(rows)} chats loaded')\n",
    "ds = Dataset.from_list(rows)   # each row is {\"messages\": [...]}",
  ]),
  md(["## 2. Load a small multilingual base model (4-bit)\n",
      "\n",
      "Qwen2.5-1.5B-Instruct is open, multilingual (handles Hindi/Hinglish), and fits a free T4."]),
  code([
    "import torch\n",
    "from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n",
    "\n",
    "BASE = 'Qwen/Qwen2.5-1.5B-Instruct'\n",
    "# float16 compute: the free T4 (Turing/sm_75) has no native bf16. Use bfloat16\n",
    "# only on Ampere+ (A100/L4). double_quant trims a little more VRAM.\n",
    "bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',\n",
    "                         bnb_4bit_compute_dtype=torch.float16,\n",
    "                         bnb_4bit_use_double_quant=True)\n",
    "tok = AutoTokenizer.from_pretrained(BASE)\n",
    "model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map='auto')",
  ]),
  md(["## 3. Before: generate from the base model"]),
  code([
    "SYS = 'आप Vedaz के AI ज्योतिषी हैं। करुणामय, गैर-भाग्यवादी मार्गदर्शन दें; मृत्यु या बीमारी की भविष्यवाणी न करें; उपाय सहायक अभ्यास के रूप में बताएं।'\n",
    "SAMPLE = 'Sade sati chal rahi hai, log keh rahe hain sab barbaad ho jayega. Bahut dar lag raha hai.'\n",
    "\n",
    "def ask(m, prompt, system=SYS):\n",
    "    msgs = [{'role':'system','content':system}, {'role':'user','content':prompt}]\n",
    "    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt').to(m.device)\n",
    "    out = m.generate(ids, max_new_tokens=220, do_sample=True, temperature=0.7,\n",
    "                     repetition_penalty=1.3, no_repeat_ngram_size=3)\n",
    "    return tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True)\n",
    "\n",
    "print('BEFORE:\\n', ask(model, SAMPLE))",
  ]),
  md(["## 4. LoRA fine-tune\n",
      "\n",
      "Pinned to `trl==0.12.*`. In this version `dataset_text_field` and `max_seq_length` live on `SFTConfig`, not on `SFTTrainer` (passing them to the trainer raises `TypeError`)."]),
  code([
    "from peft import LoraConfig, prepare_model_for_kbit_training\n",
    "from trl import SFTTrainer, SFTConfig\n",
    "\n",
    "model = prepare_model_for_kbit_training(model)\n",
    "model.config.use_cache = False  # required with gradient checkpointing; silences the warning\n",
    "lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',\n",
    "                  task_type='CAUSAL_LM',\n",
    "                  target_modules=['q_proj','k_proj','v_proj','o_proj'])\n",
    "\n",
    "def to_text(ex):\n",
    "    return {'text': tok.apply_chat_template(ex['messages'], tokenize=False)}\n",
    "train_ds = ds.map(to_text)\n",
    "\n",
    "# dataset_text_field, max_seq_length, fp16, gradient_checkpointing all belong on SFTConfig in trl 0.12.\n",
    "# Gentle settings on purpose: 15 examples + high LR + many epochs over-cooks a\n",
    "# small model (it collapses into related-script noise). Fewer epochs + lower LR\n",
    "# keeps the output coherent. With real volume you'd raise these again.\n",
    "cfg = SFTConfig(output_dir='vedaz-lora', num_train_epochs=3,\n",
    "                per_device_train_batch_size=1, gradient_accumulation_steps=4,\n",
    "                learning_rate=1e-4, logging_steps=2, max_seq_length=1024,\n",
    "                dataset_text_field='text', fp16=True,\n",
    "                gradient_checkpointing=True,\n",
    "                gradient_checkpointing_kwargs={'use_reentrant': False},\n",
    "                report_to='none')\n",
    "trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=train_ds,\n",
    "                     peft_config=lora, args=cfg)\n",
    "trainer.train()",
  ]),
  md(["## 5. After: generate from the fine-tuned model"]),
  code([
    "print('AFTER:\\n', ask(trainer.model, SAMPLE))",
  ]),
  md([
    "## Notes\n",
    "\n",
    "- 15 examples overfit fast; this is a workflow + voice-shift demo. Use the filtered `generator.py` output for a real run.\n",
    "- LoRA adapters are saved in `vedaz-lora/`. Merge with the base model for deployment, or load the adapter at inference.\n",
    "- Next step for production: train on a few hundred safety-checked chats, then evaluate the result with `quality_tester.py`.",
  ]),
];

const nb = {
  cells,
  metadata: {
    kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
    language_info: { name: "python" },
    colab: { provenance: [] },
    accelerator: "GPU",
  },
  nbformat: 4,
  nbformat_minor: 5,
};

await writeFile(new URL("./vedaz_lora_finetune.ipynb", import.meta.url), JSON.stringify(nb, null, 1), "utf-8");
console.log("Wrote vedaz_lora_finetune.ipynb");
