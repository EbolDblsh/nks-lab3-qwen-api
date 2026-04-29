from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------------ 1. Инициализация FastAPI ------------------
app = FastAPI(title="Qwen Chat API", version="1.0") 

# Монтируем папку static для раздачи HTML [cite: 225-227]
app.mount("/static", StaticFiles(directory="static"), name="static")

# ------------------ 2. Глобальная загрузка модели ------------------
model_path = "./my_qwen_final"  # Наша легкая 1.5B модель

print("[INFO] Загрузка токенизатора и модели в RAM (CPU)...") 
tokenizer = AutoTokenizer.from_pretrained(model_path) 

# Жестко указываем CPU для стабильности
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map={"": "cpu"},
    low_cpu_mem_usage=True
)

if tokenizer.pad_token is None: 
    tokenizer.pad_token = tokenizer.eos_token 

model.eval()  # Переводим в режим инференса [cite: 237]
print("[INFO] Модель успешно загружена и готова к запросам.") 

# ------------------ 3. Pydantic модели ------------------
class ChatMessage(BaseModel): 
    user: str 
    bot: str 

class ChatRequest(BaseModel): 
    message: str 
    history: list[ChatMessage] = [] 

class ChatResponse(BaseModel): 
    response: str 
# ------------------ 4. Обработчик главной страницы ------------------
@app.get("/") 
async def read_root(): 
    return FileResponse("static/index.html") 

# ------------------ 5. Основной API-эндпоинт ------------------
@app.post("/chat", response_model=ChatResponse) 
async def chat(request: ChatRequest): 
    try: 
        # Формирование промпта с историей [cite: 264]
        prompt = "" 
        for msg in request.history: 
            prompt += f"@@ПЕРВЫЙ@@{msg.user}@@ВТОРОЙ@@{msg.bot}" 
        prompt += f"@@ПЕРВЫЙ@@{request.message}@@ВТОРОЙ@@" 

        inputs = tokenizer( 
            prompt, 
            return_tensors='pt', 
            truncation=True, 
            max_length=900 
        ).to("cpu")

        with torch.no_grad():  # Экономия памяти [cite: 279]
            outputs = model.generate( 
                **inputs,
                max_new_tokens=100,  # Ограничили для скорости [cite: 282]
                pad_token_id=tokenizer.pad_token_id, 
                do_sample=True, 
                top_k=50, 
                top_p=0.9, 
                temperature=0.8, 
                repetition_penalty=1.2, 
            )

        # Декодируем и очищаем ответ [cite: 291-298]
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        input_length = len(tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True))
        response = full_response[input_length:].strip()

        if not response: 
            response = "[Модель не смогла сформулировать ответ]" 

        return ChatResponse(response=response) 

    except Exception as e: 
        raise HTTPException(status_code=500, detail=f"Ошибка инференса: {str(e)}") 

if __name__ == "__main__": 
    import uvicorn 
    uvicorn.run(app, host="0.0.0.0", port=8000) 