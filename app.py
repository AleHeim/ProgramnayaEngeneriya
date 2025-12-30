import streamlit as st
import torch
from diffusers import ZImagePipeline
from PIL import Image
import time
from transformers import pipeline

from huggingface_hub import login
token = "set your token"
login(token=token) 


# --- КОНФИГУРАЦИЯ СТРАНИЦЫ ---
st.set_page_config(
    page_title="Стримлит Прог Инж",
    page_icon="ПИ",
    layout="wide"
)

# --- ФУНКЦИЯ ДЛЯ КЭШИРОВАННОЙ ЗАГРУЗКИ МОДЕЛИ ---
@st.cache_resource
def load_pipeline():
    """Загружает и возвращает модель."""
    with st.spinner('Модель загружается.'):
        try:
            pipe = ZImagePipeline.from_pretrained(
                "Tongyi-MAI/Z-Image-Turbo",
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=False,
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipe.to(device)          
            pipeT = pipeline("text-generation", model="google/gemma-3-1b-it", device="cpu", torch_dtype=torch.bfloat16)  
            return pipe, device, pipeT
            
        except Exception as e:
            st.error(f"Не удалось загрузить модель: {str(e)}")
            return None, None, None

# Стримлит
st.title("Генератор изображений")
st.markdown("""
Эта модель создаёт высококачественные изображения по текстовому описанию на английском или китайском языке.
Просто введите запрос ниже и нажмите **Сгенерировать**.
""")

st.divider()

# Настройки
with st.sidebar:
    st.header("Настройки генерации")
    
    # Поле для ввода промпта
    prompt = st.text_area(
        "Текстовый запрос (Prompt):",
        height=100,
        value="A serene landscape with mountains and a lake at sunset, digital art"
    )
    
    # Настройки генерации
    num_steps = st.slider("Количество шагов (steps):", min_value=4, max_value=12, value=8, step=1,
                          help="Z-Image-Turbo оптимизирован для 8 шагов. Больше — качественнее, но медленнее.")
    seed = st.number_input("Случайное зерно (seed):", min_value=0, max_value=1000000, value=42,
                          help="Одно и то же зерно даёт одинаковый результат.")
    height = st.selectbox("Высота изображения:", options=[256, 768, 1024], index=1)
    width = st.selectbox("Ширина изображения:", options=[256, 768, 1024], index=1)
    
    # Кнопка генерации
    generate_button = st.button("Сгенерировать изображение", type="primary", use_container_width=True)

# Загрузка модели
# Модель загрузится автоматически при первом запуске
try:
    pipe, device, pipeT = load_pipeline()
    st.sidebar.success(f"Модель загружена на: **{device.upper()}**")
except Exception as e:
    st.error(f"Не удалось загрузить модель. Ошибка: {e}")
    st.stop()  # Останавливаем приложение, если модель не загрузилась

# Генерация изображения
col1, col2 = st.columns(2)

with col1:
    st.subheader("Ваш запрос")
    st.info(prompt)
    
    if generate_button and prompt:
        with st.spinner(f'Генерируем изображение за {num_steps} шагов...'):
            start_time = time.time()
            
            try:
                # ГЕНЕРАЦИЯ ИЗОБРАЖЕНИЯ
                generator = torch.Generator(device).manual_seed(seed)
                messages = [
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": "You need to make a prompt for image generation model, correct prompt for better result, it's the only thing you need to say, no other words, your message will go directly to a model."},]
                        },
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": prompt},]
                        },
                    ],
                ]
                prompt = pipeT(messages, max_new_tokens=50)
                st.subheader("Скорректированный запрос")
                content = prompt[0][0]['generated_text'][2]['content']
                words = content.split(', ')  # Разделяем
                result = ' '.join(words)  # Соединяем через пробел
                st.info(result)
                image = pipe(
                    prompt=result,
                    height=height,
                    width=width,
                    num_inference_steps=num_steps,
                    guidance_scale=0.0,  # Для Turbo-моделей guidance_scale должен быть 0
                    generator=generator,
                ).images[0]
                
                generation_time = time.time() - start_time
                
                # Сохранение изображения и вывод
                image_path = "generated_image.png"
                image.save(image_path)
                st.success(f"Изображение готово! Время генерации: {generation_time:.1f} сек.")
            except Exception as e:
                st.error(f"Произошла ошибка при генерации: {e}")

with col2:
    st.subheader("Результат")
    
    # Отображение сгенерированного или демо-изображения
    if generate_button and prompt:
        if 'image' in locals():
            st.image(image, caption=f"Сгенерировано по запросу: '{prompt[:50]}...'", use_column_width=True)
    else:
        # Показываем placeholder, если генерация еще не выполнялась
        st.info("Здесь будет отображаться сгенерированное изображение.")
        st.image("https://via.placeholder.com/512x512/3E3E3E/969696?text=Z-Image+Output", 
                 caption="Пример изображения появится здесь после генерации", 
                 use_column_width=True)

