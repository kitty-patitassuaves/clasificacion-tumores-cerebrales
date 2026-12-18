import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --- Configuración de la página ---
st.set_page_config(page_title="Detector de Tumores Cerebrales", page_icon="🧠", layout="centered")

st.title("🧠 Clasificador de Tumores Cerebrales (MRI)")
st.write("Sube una imagen de resonancia magnética para analizarla con los modelos entrenados.")

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
LABELS_ES = {
    'glioma': 'Glioma',
    'meningioma': 'Meningioma',
    'notumor': 'Sin Tumor (Notumor)',
    'pituitary': 'Tumor Pituitario (Pituitary)'
}

# --- Misma arquitectura SimpleCNN de tu notebook ---
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 18 * 18, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

@st.cache_resource
def cargar_modelo(tipo):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if tipo == "SimpleCNN (86.31% exactitud)":
        modelo = SimpleCNN(num_classes=4)
        modelo.load_state_dict(torch.load("modelo_simplecnn.pth", map_location=device))
    else:
        modelo = models.resnet18(weights=None)
        modelo.fc = nn.Linear(modelo.fc.in_features, 4)
        modelo.load_state_dict(torch.load("modelo_resnet18.pth", map_location=device))
    modelo.to(device)
    modelo.eval()
    return modelo, device

# --- Transformación idéntica a tu entrenamiento ---
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor()
])

# --- Interfaz de usuario ---
opcion_modelo = st.selectbox(
    "Selecciona el modelo a utilizar:",
    ["SimpleCNN (86.31% exactitud)", "ResNet18 Congelada (82.75% exactitud)"]
)

archivo = st.file_uploader("Sube una imagen MRI (JPG o PNG)", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo).convert("RGB")
    st.image(imagen, caption="Imagen cargada", width=300)

    if st.button("Analizar Imagen", type="primary"):
        with st.spinner("Procesando imagen..."):
            modelo, device = cargar_modelo(opcion_modelo)
            tensor_img = transform(imagen).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = modelo(tensor_img)
                probs = torch.softmax(outputs, dim=1)[0]
                idx_pred = torch.argmax(probs).item()
                clase_pred = CLASS_NAMES[idx_pred]
                confianza = probs[idx_pred].item() * 100

        st.success(f"**Resultado:** {LABELS_ES[clase_pred]} ({confianza:.2f}% de confianza)")

        st.subheader("Probabilidades por categoría:")
        for i, nombre in enumerate(CLASS_NAMES):
            valor = probs[i].item()
            st.write(f"**{LABELS_ES[nombre]}:** {valor*100:.2f}%")
            st.progress(valor)

st.caption("⚠️ Herramienta académica de demostración. No sustituye un diagnóstico médico profesional.")
