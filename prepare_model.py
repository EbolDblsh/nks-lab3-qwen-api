import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
lora_path = "./qwen_lora_final2"

print("1. Загрузка токенизатора...")
tokenizer = AutoTokenizer.from_pretrained(lora_path)

print("2. Загрузка базовой модели (Windows может начать использовать файл подкачки)...")
# ПОЛНОСТЬЮ удален device_map.
# low_cpu_mem_usage=True загружает веса в память последовательно, а не все разом.
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

print("3. Подключение адаптера...")
model = PeftModel.from_pretrained(base_model, lora_path)

print("4. Слияние весов (Самый тяжелый этап, может занять 5-15 минут)...")
merged_model = model.merge_and_unload()

print("5. Сохранение...")
# Сохраняем готовую модель [cite: 139-140]
merged_model.save_pretrained("./my_qwen_final")
tokenizer.save_pretrained("./my_qwen_final")
print("✅ Готово! Модель сохранена в ./my_qwen_final")