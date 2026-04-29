from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_path = "./my_qwen_final"

print("1. Загрузка токенизатора...")
tokenizer = AutoTokenizer.from_pretrained(model_path)

print("2. Загрузка модели в оперативную память (CPU)...")
# Отключаем квантование и жестко указываем процессор
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,   # Используем float16 для экономии RAM
    device_map={"": "cpu"},      # Строго CPU
    low_cpu_mem_usage=True
)
model.eval() # Перевод в режим инференса [cite: 158, 162-163]

chat_history = ""
print("\n=== Чат готов (CPU режим). Введите 'выход' для завершения. ===")

while True:
    user_input = input("Вы: ")
    if user_input.lower() == "выход": 
        break
    
    # Формат по регламенту ЛР [cite: 169-171]
    prompt = f"{chat_history}@@ПЕРВЫЙ@@{user_input}@@ВТОРОЙ@@"
    
    # Отправляем входные данные на CPU
    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
    
    # Экономим память при генерации [cite: 177-186]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,      # Уменьшил до 100, чтобы на процессоре отвечало быстрее [cite: 179]
            do_sample=True,
            top_k=50,
            top_p=0.9,
            temperature=0.8,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id

        )
    
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    input_text = tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True)
    response = full_response[len(input_text):].strip()
    
    print(f"Бот: {response}")
    chat_history += f"@@ПЕРВЫЙ@@{user_input}@@ВТОРОЙ@@{response}"