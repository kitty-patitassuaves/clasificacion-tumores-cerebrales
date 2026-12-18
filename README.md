# 🧠 Clasificación de Tumores Cerebrales en Resonancias Magnéticas (MRI)

Proyecto final para el curso de **Inteligencia Artificial I** — Universidad Nacional Micaela Bastidas de Apurímac (**UNAMBA**).

Este repositorio contiene la implementación y evaluación comparativa de dos modelos de *Deep Learning* desarrollados en **PyTorch** para la clasificación multiclase de tumores cerebrales a partir de imágenes MRI: una red convolucional propia (**SimpleCNN**) y un modelo preentrenado mediante *Transfer Learning* (**ResNet18** con capas congeladas).

---

## 📂 Conjunto de Datos (Dataset)
Debido al tamaño del conjunto de datos, las imágenes no se alojan directamente en este repositorio. Se utilizó el **Brain Tumor MRI Dataset** de Masoud Nickparvar, disponible en Kaggle:
* **Fuente:** [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
* **Estructura:** 7,200 imágenes distribuidas en 4 clases (`glioma`, `meningioma`, `notumor`, `pituitary`).
  * **Training:** 5,600 imágenes.
  * **Testing:** 1,600 imágenes (400 por clase).
* **Preprocesamiento:** Redimensionado a `150×150` píxeles y conversión a tensores (`ToTensor()`).

---

## 🛠️ Tecnologías y Decisiones Técnicas
* **Entorno:** Python 3.13 en Visual Studio Code (Jupyter Notebook: `proyecto_tumores.ipynb`).
* **Frameworks:** `torch` y `torchvision` (PyTorch), `numpy` y `matplotlib`.
* **Nota de implementación:** Se migró de TensorFlow/scikit-learn a **PyTorch + NumPy** debido a políticas de seguridad de Windows (*Smart App Control*) que bloquearon librerías dinámicas (DLL). Las métricas de evaluación (Matriz de Confusión, Precision, Recall y F1-Score) fueron implementadas directamente con NumPy.

---

## 📊 Resultados Comparativos (5 épocas en CPU)

| Métrica | SimpleCNN (Desde cero) | ResNet18 (Transfer Learning) |
| :--- | :---: | :---: |
| **Precisión en Entrenamiento (Época 5)** | **92.43%** | 87.77% |
| **Precisión Real en Testing (1,600 img)** | **86.31%** | 82.75% |
| **F1-Score (`glioma`)** | 0.79 | 0.79 |
| **F1-Score (`meningioma`)** | **0.81** | 0.70 |
| **F1-Score (`notumor`)** | **0.92** | 0.89 |
| **F1-Score (`pituitary`)** | **0.93** | 0.90 |

### Hallazgos Principales
* **SimpleCNN superó a ResNet18 (+3.56% en Testing):** Al congelar las capas extractoras de ResNet18 para optimizar el entrenamiento en CPU, el modelo no pudo adaptar sus filtros (preentrenados en fotografías cotidianas de *ImageNet*) a las texturas médicas de las resonancias magnéticas.
* **Principal reto:** La confusión entre `glioma` y `meningioma`, debido a sus similitudes visuales en ciertos cortes anatómicos.
* **Alta confiabilidad en ausencia de tumor:** Ambos modelos acertaron **395 de 400** casos en la clase `notumor` (*Recall* = 0.99).

---

## 🚀 Ejecución
1. Descargar el dataset desde Kaggle y descomprimirlo en la carpeta local del proyecto.
2. Ajustar las rutas de `Training` y `Testing` en la primera celda de `proyecto_tumores.ipynb`.
3. Ejecutar las celdas de entrenamiento y evaluación en Jupyter Notebook / VS Code.
