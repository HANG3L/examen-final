# 🎫 HelpDesk AI — Enrutador Inteligente de Tickets

### 🚀 App desplegada: **[https://examen-final-angel-rivera.streamlit.app/](https://examen-final-angel-rivera.streamlit.app/)**

Examen práctico de **Computación en la Nube** — Opción B: Procesamiento de Lenguaje Natural (NLP).

## ¿Qué hace?
Un agente o cliente pega un correo, queja o ticket en texto libre (en español) y la app:
1. **Clasifica** el motivo del ticket (77 intenciones) con una red neuronal entrenada en Google Colab.
2. **Enruta** el ticket a un departamento: Seguridad y Fraude, Cancelaciones, Facturación y Cargos, Cuenta y Verificación, Pagos y Transferencias o Soporte de Tarjetas.
3. Asigna **prioridad** (Urgente, Alta, Media, Baja) y **fecha límite de respuesta (SLA)**, con alerta para casos urgentes.
4. Genera una **respuesta sugerida** editable, lista para enviar y descargar.
5. Permite clasificar **tickets en lote** subiendo un CSV con una columna `texto`.

Si la confianza del modelo es menor a 40 %, el ticket se manda a **revisión manual**.

## Arquitectura en la nube
| Etapa | Herramienta |
|---|---|
| Datos | Banking77 (PolyAI, disponible en Hugging Face / Kaggle) — 13,083 tickets etiquetados, traducidos al español con `Helsinki-NLP/opus-mt-en-es` |
| Entrenamiento | Google Colab con GPU — `notebook_examen.ipynb` |
| Repositorio | GitHub |
| Servicio web | Streamlit Community Cloud |

## Modelo
- Traducción automática del dataset de inglés a español en Colab (GPU).
- Limpieza (minúsculas, sin tildes, sin caracteres especiales, sin nulos ni duplicados) y tokenización con `TextVectorization` (`max_length = 40`).
- División 80 % entrenamiento / 20 % prueba.
- Red neuronal Keras: `Embedding → GlobalAveragePooling1D → Dense(256) → Dropout → Dense(77, softmax)`.
- Métricas en el notebook: Accuracy, reporte de clasificación (F1-Score), matriz de confusión y prueba con 3 tickets escritos a mano.

## Archivos
```
├── app.py                 # Aplicación web en Streamlit
├── notebook_examen.ipynb  # Notebook ejecutado en Google Colab
├── modelo.keras           # Modelo entrenado
├── vocabulario.json       # Vocabulario del tokenizador (necesario para la inferencia)
├── config_modelo.json     # Clases, enrutamiento y parámetros (max_len)
├── requirements.txt       # Librerías para Streamlit Cloud
└── README.md
```
