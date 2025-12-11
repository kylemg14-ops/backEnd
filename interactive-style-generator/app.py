import base64
import json
from io import BytesIO
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
from PIL import Image
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

# --- AI 核心引入 ---
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from controlnet_aux import CannyDetector 
# --- ------------- ---


# --- 資料模型 (Pydantic) ---
# 確保 GenerationParams 定義在所有使用它的程式碼之前
class GenerationParams(BaseModel):
    prompt: str = Field(
        ..., 
        example="a dramatic oil painting, vintage style",
        description="正面的風格描述 Prompt"
    )
    negative_prompt: Optional[str] = Field(
        None, 
        example="low quality, blurry, bad anatomy",
        description="排除不想要的元素 (可選)"
    )
    steps: int = Field(50, ge=10, le=150)
    cfg_scale: float = Field(7.0, ge=1.0, le=20.0)


# --- 模型載入與配置 (應用程式啟動時執行) ---

# 設置預處理器
PREPROCESS_TYPE = "Canny" 
preprocessor = CannyDetector() 

# 檢查 CUDA 是否可用，並設定設備
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"--- 設備準備就緒: {device} ---")

# 暫時使用 float32 精度，以確保彩色輸出，排除 float16 潛在問題
torch_dtype = torch.float32 

try:
    # 1. 載入 ControlNet 條件控制模型
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_canny", # ControlNet Canny 模型
        torch_dtype=torch_dtype
    )

    # 2. 載入 Stable Diffusion 基礎模型
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", 
        controlnet=controlnet,
        torch_dtype=torch_dtype
    )

    # 3. 移至目標設備 (GPU/CPU)
    pipe.to(device)
    print("--- 核心 AI 模型載入成功 ---")
    
except Exception as e:
    print(f"--- 警告: AI 模型載入失敗，將使用模擬結果。錯誤: {e} ---")
    pipe = None
    # 這裡可以選擇退出，或像現在一樣，用模擬來讓 API 保持運行

# --- 核心函數 ---

def preprocess_image(image: Image.Image, preprocessor_type: str) -> Image.Image:
    """實際圖片預處理, 提取 ControlNet 條件圖"""
    
    print(f"--- 執行 {preprocessor_type} 預處理, 生成 ControlNet 條件圖 ---")
    
    # 使用 CannyDetector 處理圖片
    # 輸出是 PIL.Image 格式
    control_image = preprocessor(image) 
    
    return control_image

def run_generation_model(
    original_image: Image.Image, 
    control_image: Image.Image, 
    params: GenerationParams
) -> Image.Image:
    """執行核心生成模型 (Stable Diffusion + ControlNet) 推理過程"""
    
    if pipe is None:
        print("--- 執行模擬生成 (AI 模型載入失敗) ---")
        # 返回黑白反色作為模擬結果 (舊的模擬邏輯)
        return Image.eval(original_image, lambda x: 255 - x)

    print(f"--- 執行 Stable Diffusion ControlNet 推理 ---")
    
    # 實際呼叫 Diffusers Pipeline
    generated_image = pipe(
        prompt=params.prompt, 
        image=control_image, # ControlNet 條件圖
        negative_prompt=params.negative_prompt,
        num_inference_steps=params.steps,
        guidance_scale=params.cfg_scale,
    ).images[0]
    
    return generated_image


# --- FastAPI 應用程式 (後端伺服器) ---
app = FastAPI(title="互動式風格生成器 API", description="影像風格化生成服務")

# CORS 配置 (必須存在，否則前端無法接收響應)
origins = [
    "http://localhost",
    "http://localhost:8080", 
    "http://localhost:5173",
    "http://127.0.0.1:8080",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    """根路由：確認服務是否運行"""
    return {"message": "Interactive Style Generator Backend is running."}

@app.post("/generate_style")
async def generate_style(
    file: UploadFile = File(...),
    params_json: str = Form(...)
):
    """接收圖片和 Prompt, 執行風格化生成"""
    
    # 1. 資料驗證 (Pydantic)
    try:
        params_dict = json.loads(params_json)
        params = GenerationParams(**params_dict)
    except Exception as e:
        # 錯誤來自於前端傳輸的 JSON 格式問題
        raise HTTPException(
            status_code=400, 
            detail=f"Prompt 或參數格式錯誤: {e}"
        )

    # 2. 讀取並驗證圖片
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="上傳檔案必須是圖片格式")

    try:
        image_data = await file.read()
        original_image = Image.open(BytesIO(image_data)).convert("RGB")
        print(f"--- 成功讀取圖片: {file.filename} ---")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"圖片讀取失敗: {e}")

    # 3. 圖片預處理 (ControlNet 條件圖)
    control_image = preprocess_image(original_image, PREPROCESS_TYPE)

    # 4. 核心生成模型推理
    try:
        generated_image = run_generation_model(original_image, control_image, params)
    except Exception as e:
        # 捕獲模型推理時的錯誤 (例如 OOM 或其他 PyTorch 錯誤)
        raise HTTPException(
            status_code=500,
            detail=f"模型推理失敗 (Model Inference Failed): {e}. 請檢查 GPU 顯存或模型載入配置。"
        )

    # 5. 圖片輸出處理 (Base64 編碼)
    buffer = BytesIO()
    generated_image.save(buffer, format="JPEG") 
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    
    return {
        "status": "success",
        "generated_image_base64": image_base64,
        "style_applied": params.prompt
    }


# --- 運行服務 (Uvicorn) ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)