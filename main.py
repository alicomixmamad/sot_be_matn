import os
import shutil
import whisper
from fastapi import FastAPI, Request, File, UploadFile, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import uvicorn

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# ساخت پوشه موقت برای ذخیره فایل‌های آپلود شده
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# نگه داشتن مدل‌ها در حافظه تا بار اول دانلود شوند و دفعات بعد سریع باشند
models = {}

def get_model(model_size: str):
    if model_size not in models:
        print(f"Loading model: {model_size}...")
        models[model_size] = whisper.load_model(model_size)
    return models[model_size]

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})

@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    model_size: str = Form("base")
):
    try:
        # ذخیره فایل آپلود شده در سرور
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # دریافت مدل
        model = get_model(model_size)
        
        # تنظیم زبان
        lang = None if language == "auto" else language
        
        # تبدیل صوت به متن
        result = model.transcribe(file_path, language=lang, fp16=False)
        text = result["text"]

        # پاک کردن فایل پس از پردازش
        os.remove(file_path)

        return JSONResponse({"status": "success", "text": text})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)